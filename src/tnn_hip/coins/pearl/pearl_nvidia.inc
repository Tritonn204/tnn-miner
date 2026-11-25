// Private to pearl_gpu.cpp. Modules and constant bindings belong to one worker.
struct NvidiaPipeline {
    oroModule_t checkpoint_module = nullptr;
    oroModule_t prepare_module = nullptr;
    oroModule_t finish_module = nullptr;
    oroFunction_t checkpoint = nullptr;
    oroFunction_t finish = nullptr;
    Buffer transcripts;
    unsigned launch_config[6]{};
    unsigned grid_x = 0, grid_y = 0;
    uint64_t tickets = 0;

    ~NvidiaPipeline() {
        if (finish_module) (void)oroModuleUnload(finish_module);
        if (prepare_module) (void)oroModuleUnload(prepare_module);
        if (checkpoint_module) (void)oroModuleUnload(checkpoint_module);
    }

    void initialize(native::Shape shape) {
#ifdef TNN_PEARL_CUDA_AOT
        checked(oroModuleLoadData(&checkpoint_module, cuda_aot::checkpoint), "Load Pearl CUDA checkpoint");
        checked(oroModuleLoadData(&prepare_module, cuda_aot::prepare), "Load Pearl CUDA preparation");
        checked(oroModuleLoadData(&finish_module, cuda_aot::finish), "Load Pearl CUDA finishing");
        checked(oroModuleGetFunction(&checkpoint, checkpoint_module, "pearl_nvidia_checkpoint"),
                "Find Pearl CUDA checkpoint");
        checked(oroModuleGetFunction(&finish, finish_module, "pearl_nvidia_finish"),
                "Find Pearl CUDA finishing");

        oroDeviceptr address;
        size_t bytes = 0;
        checked(oroModuleGetGlobal(&address, &bytes, checkpoint_module, "pearl_nvidia_launch_config"),
                "Read Pearl CUDA launch contract");
        if (bytes != sizeof(launch_config)) throw std::runtime_error("Pearl CUDA launch ABI mismatch");
        checked(oro_safe_memcpy(launch_config, reinterpret_cast<void*>(address), bytes, oroMemcpyDeviceToHost),
                "Copy Pearl CUDA launch contract");
        if (launch_config[0] != 256 || launch_config[1] != 128 || launch_config[2] != 256 ||
            launch_config[4] != 32 || launch_config[5] != tnn::hip::iris::gemm::nvidia::Interleaved32::id ||
            shape.m % launch_config[0] || shape.n % launch_config[1])
            throw std::runtime_error("Unqualified Pearl CUDA geometry");
        unsigned prepare_layout = 0;
        checked(oroModuleGetGlobal(&address, &bytes, prepare_module, "pearl_nvidia_prepare_layout"),
                "Read Pearl CUDA preparation layout");
        if (bytes != sizeof(prepare_layout)) throw std::runtime_error("Pearl CUDA preparation ABI mismatch");
        checked(oro_safe_memcpy(&prepare_layout, reinterpret_cast<void*>(address), bytes, oroMemcpyDeviceToHost),
                "Copy Pearl CUDA preparation layout");
        if (prepare_layout != launch_config[5]) throw std::runtime_error("Pearl CUDA operand layout mismatch");
        // oroFuncSetAttribute maps to cudaFuncSetAttribute (runtime function
        // addresses). A module-loaded CUfunction requires the driver API.
        if (!cuda_dynamic_shared(reinterpret_cast<void*>(checkpoint), int(launch_config[3])))
            throw std::runtime_error("Cannot opt Pearl CUDA module into dynamic shared memory");

        tickets = uint64_t(shape.m) * shape.n / 128;
        transcripts.allocate(size_t(tickets) * 64);
        int log = 0;
        const unsigned columns = shape.n / launch_config[1];
        while ((2u << log) <= launch_config[4] && (2u << log) <= columns && columns % (2u << log) == 0) ++log;
        struct Binding { unsigned n; int log; uint8_t* sink; } binding{shape.n, log, transcripts.data()};
        static_assert(sizeof(Binding) == 16);
        checked(oroModuleGetGlobal(&address, &bytes, checkpoint_module, "pearl_checkpoint_binding"),
                "Bind Pearl CUDA transcripts");
        if (bytes != sizeof(binding)) throw std::runtime_error("Pearl CUDA binding ABI mismatch");
        checked(oro_safe_memcpy(reinterpret_cast<void*>(address), &binding, bytes, oroMemcpyHostToDevice),
                "Copy Pearl CUDA binding");
        grid_x = (shape.m / launch_config[0]) << log;
        grid_y = columns >> log;
#else
        (void)shape;
        throw std::runtime_error("This build does not contain Pearl CUDA AOT modules");
#endif
    }

    void execute(native::Shape shape, uint8_t* a, uint8_t* b, uint8_t* seed,
                 uint8_t* target, uint8_t* winners, uint8_t* result,
                 unsigned capacity, oroStream_t stream) {
        void* gemm_args[]{&a, &b, &shape.m, &shape.n, &shape.k};
        checked(oroModuleLaunchKernel(checkpoint, grid_x, grid_y, 1, launch_config[2], 1, 1,
            launch_config[3], stream, gemm_args, nullptr), "Pearl CUDA checkpoint launch");
        auto input = transcripts.data();
        void* finish_args[]{&input, &tickets, &shape.n, &seed, &target, &winners, &result, &capacity};
        checked(oroModuleLaunchKernel(finish, unsigned((tickets + 127) / 128), 1, 1,
            128, 1, 1, 0, stream, finish_args, nullptr), "Pearl CUDA finishing launch");
    }
};
