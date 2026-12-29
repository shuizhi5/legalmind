"""结构化切分法规文本 → 按「编 / 章 / 节 / 条」层级切块，保留元数据。

用法：python scripts/build_law_corpus.py
读 data/laws/*.txt（纯文本，每条一行或多行），输出 data/law_articles.jsonl
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAW_DIR = ROOT / "data" / "laws"
OUT = ROOT / "data" / "law_articles.jsonl"

CN_NUM = "一二三四五六七八九十百千零两"
RE_BOOK = re.compile(rf"^第[{CN_NUM}]+编[\s\u2002]+(.+)$")
RE_CHAPTER = re.compile(rf"^第[{CN_NUM}]+章[\s\u2002]+(.+)$")
RE_SECTION = re.compile(rf"^第[{CN_NUM}]+节[\s\u2002]+(.+)$")
RE_ARTICLE = re.compile(rf"^(第[{CN_NUM}]+条)[\s\u2002]*(.*)$")


def clean(s: str) -> str:
    return re.sub(r"[\u2002\u3000\xa0]", " ", s).strip()


def parse_law(path: Path, law_name: str):
    lines = [clean(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 跳过目录：定位正文起点（最后一个「第一编」之前出现过目录）
    start = 0
    for i, l in enumerate(lines):
        if RE_ARTICLE.match(l):
            # 往上回退到最近的「第X编」行
            for j in range(i, -1, -1):
                if RE_BOOK.match(lines[j]):
                    start = j
                    break
            break
    book = chapter = section = ""
    cur = None
    items = []
    for l in lines[start:]:
        m = RE_BOOK.match(l)
        if m:
            book = clean(m.group(1)); chapter = section = ""; continue
        m = RE_CHAPTER.match(l)
        if m:
            chapter = clean(m.group(1)); section = ""; continue
        m = RE_SECTION.match(l)
        if m:
            section = clean(m.group(1)); continue
        m = RE_ARTICLE.match(l)
        if m:
            if cur:
                items.append(cur)
            cur = {
                "law": law_name,
                "article_no": m.group(1),          # 第X条
                "book": book,
                "chapter": chapter,
                "section": section,
                "text": m.group(2).strip(),
            }
        elif cur is not None:
            cur["text"] = (cur["text"] + "\n" + l).strip()
    if cur:
        items.append(cur)
    return items


def main():
    all_items = []
    for f in sorted(LAW_DIR.glob("*.txt")):
        law_name = f.stem
        items = parse_law(f, law_name)
        print(f"{law_name}: {len(items)} 条")
        all_items += items

    with OUT.open("w", encoding="utf-8") as fh:
        for idx, it in enumerate(all_items, 1):
            it["id"] = f"{it['law']}-{it['article_no']}-{idx}"
            it["source"] = f"《{it['law']}》{it['article_no']}"
            # 检索用正文：法名 + 章节 + 条文，保留层级上下文
            ctx = " ".join(x for x in [it["book"], it["chapter"], it["section"]] if x)
            it["content"] = f"《{it['law']}》{it['book']} {ctx}\n{it['article_no']} {it['text']}"
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"总条文 {len(all_items)} → {OUT}")


if __name__ == "__main__":
    sys.exit(main())
