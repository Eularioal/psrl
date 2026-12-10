"""Register the pet-configure figure in catalog.json and render its screen pages."""

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOC = "docs/tools/vscode/01-语言服务_PET环境发现与Python修复.md"

SPEC = {
    "id": "pet-configure",
    "kind": "pet",
    "title": "IDE 语言服务：PET configure 为什么卡住",
    "caption": (
        "例子：打开远程工作区后，Python 扩展把「去哪里找解释器」交给 pet server。"
        "configure 返回前必须把 environmentDirectories 的通配走成真实目录，网络盘上走不完，"
        "于是 30 秒超时、重启三次后放弃。清空该字段后同样的请求 0.00 秒返回。"
        "数据为 2026-12-08 本机实测，教学分图按编号阅读。"
    ),
    "status": "reported",
    "documents": [DOC],
    "reading_question": "为什么只是打开工作区，选解释器就报 PET 失败？",
    "explanation_review": {
        "target_questions": [
            "PET 与扩展宿主之间是什么关系，configure 只是什么？",
            "configure 里的四个字段分别从哪里来？",
            "为什么这个请求会阻塞到超时？",
            "超时之后发生了什么，修复为什么只需清空一个字段？",
        ],
        "reading_order": [
            "两个进程与 JSON-RPC 通道",
            "configure 的字段与来源",
            "通配展开要遍历文件树",
            "超时连锁与修复前后对比",
        ],
        "source": "pet_configure.py",
    },
    "screen_preview": {
        "png": "pet-configure-screen.png",
        "svg": "pet-configure-screen.svg",
        "layout": "panels",
        "width": 800,
        "max_height": 600,
        "source": "screen.py",
        "scope": "Numbered screen panels. Original objects, evidence and editable full figure retained.",
        "pages": [],
    },
}

PLACEMENT = {
    "document": DOC,
    "figure": "pet-configure",
    "section": None,
    "actual_section": "机制解释小节之后",
}


def main():
    path = ROOT / "catalog.json"
    catalog = json.loads(path.read_text())
    catalog["figures"] = [item for item in catalog["figures"] if item["id"] != SPEC["id"]] + [SPEC]
    catalog["placements"] = [item for item in catalog["placements"] if item["figure"] != SPEC["id"]] + [PLACEMENT]
    path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")

    screen = runpy.run_path(str(ROOT / "screen.py"))
    record = screen["render"](SPEC)
    screen["persist"](catalog, [record])
    print("pages:", len(record["pages"]))
    for page in record["pages"]:
        print(" ", page["png"], page["width"], page["height"])


if __name__ == "__main__":
    main()
