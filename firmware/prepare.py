"""Assemble Arduino sketch folders. Edit templates, not the generated copies."""
from pathlib import Path
from shutil import copyfile
import re
base = Path(__file__).resolve().parent
for source in sorted((base/"templates").iterdir()):
    if not source.is_dir():
        continue
    for name in (["time_wroom","time_cam"] if source.name=="esp32_h32" else [source.name]):
        target = base/"build"/name
        target.mkdir(parents=True,exist_ok=True)
        for p in list(source.glob("*.h"))+list((base/"shared").glob("*.h")):
            copyfile(p,target/p.name)
        sketch = (source/(source.name+".ino")).read_text(encoding="utf-8")
        if name=="time_cam":
            sketch = sketch.replace('RA_BOARD "esp32_wroom32"', 'RA_BOARD "esp32_cam"')
        ino = target/(name+".ino")
        ino.write_text(sketch,encoding="utf-8")
        for p in [ino,*target.glob("*.h")]:
            for header in re.findall(r'#include\s+"([^"/]+)"',p.read_text(encoding="utf-8")):
                if header not in ("Arduino.h","mbed_stats.h") and not (target/header).exists():
                    raise FileNotFoundError(target/header)
        print(ino.relative_to(base))
