"""Embed AOT device modules; this script runs only during a CUDA-enabled build."""
import pathlib
import sys

output = pathlib.Path(sys.argv[1])
lines = ['#pragma once', 'namespace tnn::pearl::cuda_aot {']
for filename in sys.argv[2:]:
    path = pathlib.Path(filename)
    data = path.read_bytes()
    lines.append(f'alignas(16) inline constexpr unsigned char {path.stem}[] = {{')
    for start in range(0, len(data), 24):
        lines.append(','.join(str(byte) for byte in data[start:start + 24]) + ',')
    lines.append('};')
lines.append('}')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
