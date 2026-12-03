"""获取固定版本的 MuJoCo 运行资源，或从现有项目工作区复制。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("assets.json")


def verify(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == expected


def obtain(asset, workspace):
    relative = Path(asset["path"])
    dest = ROOT / relative
    expected = asset["sha256"]
    if verify(dest, expected):
        return f"已验证 {relative}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=dest.parent, prefix=".asset-", delete=False) as output:
            tmp = Path(output.name)
            if workspace is not None:
                with (workspace / relative).open("rb") as source:
                    shutil.copyfileobj(source, output)
            else:
                request = Request(asset["url"], headers={"User-Agent": "H7-L67-asset-setup"})
                with urlopen(request, timeout=45) as source:
                    shutil.copyfileobj(source, output)
        if not verify(tmp, expected):
            raise ValueError(f"资源校验失败 {relative}")
        tmp.replace(dest)
        return f"已就绪 {relative}"
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-workspace", type=Path, help="含原始网格和场景的项目根目录")
    args = parser.parse_args()
    assets = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for message in pool.map(lambda entry: obtain(entry, args.from_workspace), assets):
            print(message, flush=True)
    print(f"运行资源全部就绪，共 {len(assets)} 个文件。")


if __name__ == "__main__":
    main()
