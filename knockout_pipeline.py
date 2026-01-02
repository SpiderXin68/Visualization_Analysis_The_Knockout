# -*- coding: utf-8 -*-
"""
The Knockout（狂飙）文本分析 + 人物关系网（网络分析）全流程脚本
已支持“别名/简称合并”为标准人名（如：小龙->唐小龙，小虎->唐小虎，晓晨->高晓晨，小盛->高启盛）
输出：人物频次图/表、全文人物网络图(按社区着色)/节点表/边表、分卷动态网络、事件专题模块

依赖：
pip install jieba wordcloud networkx pandas matplotlib numpy

运行示例：
python knockout_pipeline_no_gephi_alias.py --input "The Knockout.txt" --outdir "out_knockout" --event "强盛集团,旧厂街,教育整顿,保护伞,专案组" --mode paragraph
"""

import os
import re
import sys
import argparse
import itertools
from collections import Counter, defaultdict

import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")  # jieba 依赖链警告（可忽略）

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

import jieba
import jieba.posseg as pseg
from wordcloud import WordCloud

# ========== 1) 可调参数 ==========
DEFAULT_N_VOLUMES = 5   # 分卷数量
TOP_K_CHAR = 30   #最多选多少个角色进入人物网络（节点数上限）
MIN_CHAR_TOTAL_FREQ = 30   # 人物总频次阈值
MIN_EDGE_WEIGHT = 3    # 人物间最小关联权重
COOCCUR_MODE = "paragraph"   # "paragraph" 或 "dialogue_like"

# 词云字体（Windows 常见：C:/Windows/Fonts/simhei.ttf）
FONT_PATH = r"C:/Windows/Fonts/simhei.ttf"

BUILTIN_STOPWORDS = {
    "的","了","是","在","和","就","都","也","还","我","你","他","她","我们","他们","你们",
    "一个","没有","什么","自己","这","那","有","把","着","说","道","问","等","对","要","被",
    "让","到","去","上","下","中","及","与","但","而","其","并","或","更","很","又","再",
    "因为","所以","如果","已经","不是","就是","可能","不会","不能","可以","还是","一下",
    "然后","现在","时候","这里","那里","这样","那样"
}

# 可选：预置核心人物（提高中文人名识别稳定性）
PRESET_NAMES = [
    "安欣","高启强","高启盛","高启兰","李响","孟钰","孟德海","安长林","张彪","曹闯",
    "唐小龙","唐小虎","陈书婷","徐江","老默","黄瑶","高晓晨","杨健","徐忠","纪泽",
    "赵立冬","龚开疆","蒋天","泰叔","孙旭","郭文杰","陆寒"
]

#  别名/简称 -> 标准人名（canonical）
ALIAS_TO_CANON = {
    "小龙": "唐小龙",
    "小虎": "唐小虎",
    "晓晨": "高晓晨",
    "小盛": "高启盛",
}

CANON_TO_ALIASES = defaultdict(list)
for a, c in ALIAS_TO_CANON.items():
    CANON_TO_ALIASES[c].append(a)

#  黑名单：明显不是人名、但容易被当人名统计进去
NAME_BLACKLIST = {"明白"}

# ========== 2) 工具函数 ==========
def setup_chinese_font():
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "Noto Sans CJK SC"]

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def savefig(path):
    ensure_dir(os.path.dirname(path))
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = txt.replace("：", ":")
    return txt

def normalize_text(txt: str) -> str:
    txt = re.sub(r"-{6,}\n", "\n", txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    return txt

def split_paragraphs(txt: str):
    return [p.strip() for p in re.split(r"\n\s*\n", txt) if p.strip()]

def split_sections_by_chapter_markers(txt: str):
    """
    优先按“第X章”切分；找不到则按固定段落步长粗切为 SECTION_***
    """
    pattern = re.compile(r"^\s*(第[一二三四五六七八九十百零0-9]+章[^\n]*)\s*$", re.M)
    matches = list(pattern.finditer(txt))
    if len(matches) <= 1:
        paras = split_paragraphs(txt)
        step = max(50, len(paras)//60)
        sections = []
        for i in range(0, len(paras), step):
            title = f"SECTION_{i//step+1:03d}"
            body = "\n".join(paras[i:i+step])
            sections.append((title, body))
        return sections

    sections = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(txt)
        title = m.group(1).strip()
        body = txt[start:end].strip()
        sections.append((title, body))
    return sections

def load_stopwords(path=None):
    sw = set(BUILTIN_STOPWORDS)
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip()
                if w:
                    sw.add(w)
    return sw

def add_custom_names(names):
    for n in names:
        if n and len(n) >= 2:
            jieba.add_word(n, tag="nr")

#  统一判断“某标准名是否在文本单元中出现”（支持别名）
def canon_in_unit(canon: str, unit: str) -> bool:
    if canon in unit:
        return True
    return any(a in unit for a in CANON_TO_ALIASES.get(canon, []))

#  统计“某标准名在文本中出现次数”（本名 + 别名）
def canon_count_in_text(canon: str, txt: str) -> int:
    base = txt.count(canon)
    alias_sum = sum(txt.count(a) for a in CANON_TO_ALIASES.get(canon, []))
    return base + alias_sum

# ========== 3) 人物抽取 ==========
def auto_extract_person_names(txt: str, min_freq: int = 10):
    c = Counter()
    for w, flag in pseg.cut(txt):
        if flag == "nr" and 2 <= len(w) <= 4:
            c[w] += 1
    return [w for w, f in c.most_common() if f >= min_freq]

def build_character_list(txt: str, top_k=TOP_K_CHAR, min_total_freq=MIN_CHAR_TOTAL_FREQ, preset=None):
    preset = preset or []
    add_custom_names(preset)

    auto_names = auto_extract_person_names(txt, min_freq=15)
    candidates = set(preset) | set(auto_names)

    #  别名不允许作为独立角色进入候选
    candidates -= set(ALIAS_TO_CANON.keys())

    #  黑名单剔除
    candidates -= set(NAME_BLACKLIST)

    #  用 substring count + alias 合并计“真实出现次数”
    counts = Counter()
    for n in candidates:
        if len(n) >= 2:
            counts[n] = canon_count_in_text(n, txt)

    counts = Counter({k: v for k, v in counts.items() if v >= min_total_freq})
    final = [k for k, _ in counts.most_common(top_k)]
    return final, counts

# ========== 4) 构建关系网络 ==========
def is_dialogue_like_paragraph(p: str) -> bool:
    lines = p.split("\n")
    for ln in lines:
        ln = ln.strip()
        if re.match(r"^[\u4e00-\u9fff]{2,6}:", ln):
            return True
    return False

def build_cooccurrence_graph(units, characters, min_edge_weight=MIN_EDGE_WEIGHT, mode="paragraph"):
    G = nx.Graph()
    for c in characters:
        G.add_node(c)

    for u in units:
        if mode == "dialogue_like" and (not is_dialogue_like_paragraph(u)):
            continue

        #  alias-aware：段落出现“小龙”也算“唐小龙”出现
        present = []
        for c in characters:
            if canon_in_unit(c, u):
                present.append(c)

        present = sorted(set(present))
        if len(present) < 2:
            continue

        for a, b in itertools.combinations(present, 2):
            if G.has_edge(a, b):
                G[a][b]["weight"] += 1
            else:
                G.add_edge(a, b, weight=1)

    weak = [(a, b) for a, b, d in G.edges(data=True) if d.get("weight", 1) < min_edge_weight]
    G.remove_edges_from(weak)

    isolates = [n for n in G.nodes() if G.degree(n) == 0]
    G.remove_nodes_from(isolates)
    return G

def compute_network_metrics(G: nx.Graph):
    if G.number_of_nodes() == 0:
        return {}, pd.DataFrame(), []

    deg = dict(G.degree())
    wdeg = dict(G.degree(weight="weight"))
    btw = nx.betweenness_centrality(G, weight="weight", normalized=True)
    pr = nx.pagerank(G, weight="weight")

    comms = list(nx.algorithms.community.greedy_modularity_communities(G, weight="weight"))
    comm_id = {}
    for i, cset in enumerate(comms):
        for n in cset:
            comm_id[n] = i

    df = pd.DataFrame({
        "node": list(G.nodes()),
        "degree": [deg[n] for n in G.nodes()],
        "weighted_degree": [wdeg[n] for n in G.nodes()],
        "betweenness": [btw[n] for n in G.nodes()],
        "pagerank": [pr[n] for n in G.nodes()],
        "community": [comm_id.get(n, -1) for n in G.nodes()]
    }).sort_values(["weighted_degree", "pagerank"], ascending=False)

    summary = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "density": nx.density(G),
        "n_communities": len(comms)
    }
    return summary, df, comms

def graph_to_edge_table(G: nx.Graph) -> pd.DataFrame:
    rows = []
    for u, v, d in G.edges(data=True):
        rows.append({"source": u, "target": v, "weight": d.get("weight", 1)})
    return pd.DataFrame(rows).sort_values("weight", ascending=False)

# ========== 5) 可视化 ==========
def plot_top_characters(char_counts: Counter, outpath: str, topn=15, title="Top角色出现次数"):
    setup_chinese_font()
    top = char_counts.most_common(topn)
    names = [x[0] for x in top][::-1]
    vals = [x[1] for x in top][::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(names, vals)
    plt.title(title)
    plt.xlabel("次数")
    savefig(outpath)

def plot_network(G: nx.Graph, outpath: str, title="人物关系网（共现）"):
    setup_chinese_font()
    if G.number_of_nodes() == 0:
        return

    _, node_df, _ = compute_network_metrics(G)

    pos = nx.spring_layout(G, seed=42, k=0.7)

    wdeg = dict(G.degree(weight="weight"))
    sizes = np.array([wdeg[n] for n in G.nodes()], dtype=float)
    sizes = 300 + 2500 * (sizes / sizes.max()) if sizes.max() > 0 else 600

    weights = np.array([G[u][v]["weight"] for u, v in G.edges()], dtype=float)
    widths = 0.3 + 4.0 * (weights / weights.max()) if len(weights) and weights.max() > 0 else 1.0

    comm = node_df.set_index("node")["community"].to_dict()
    cmap = plt.colormaps.get_cmap("tab20")
    node_colors = [cmap(int(comm.get(n, 0)) % 20) for n in G.nodes()]

    plt.figure(figsize=(11, 9))
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.45)
    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=node_colors, alpha=0.92)
    nx.draw_networkx_labels(G, pos, font_size=10)
    plt.title(title)
    plt.axis("off")
    savefig(outpath)

def plot_wordcloud(words_counter: Counter, outpath: str, title="词云"):
    setup_chinese_font()
    if not words_counter:
        return
    wc = WordCloud(
        font_path=FONT_PATH if os.path.exists(FONT_PATH) else None,
        width=1200, height=800,
        background_color="white",
        max_words=200
    )
    img = wc.generate_from_frequencies(dict(words_counter))
    plt.figure(figsize=(10, 7))
    plt.imshow(img, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    savefig(outpath)

def plot_event_count_by_section(section_counts, outpath, title="事件在各小节出现次数"):
    setup_chinese_font()
    x = np.arange(len(section_counts))
    y = np.array(section_counts, dtype=int)
    plt.figure(figsize=(12, 5))
    plt.scatter(x, y, s=14)
    plt.plot(x, y, linewidth=1)
    plt.title(title)
    plt.xlabel("小节索引（按文本顺序）")
    plt.ylabel("次数")
    savefig(outpath)

def plot_stacked_percentage(df_counts, outpath, title="人物在各卷的事件出场百分比分布"):
    setup_chinese_font()
    pct = df_counts.div(df_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) * 100
    pct = pct.loc[pct.sum(axis=1).sort_values(ascending=False).index]

    plt.figure(figsize=(12, 6))
    bottom = np.zeros(len(pct))
    x = np.arange(len(pct))
    for col in pct.columns:
        plt.bar(x, pct[col].values, bottom=bottom, label=col)
        bottom += pct[col].values
    plt.xticks(x, pct.index, rotation=60, ha="right")
    plt.ylabel("百分比(%)")
    plt.title(title)
    plt.legend(ncol=3, fontsize=9)
    savefig(outpath)

def plot_lines(df_ratio, outpath, title, ylabel="比例"):
    setup_chinese_font()
    plt.figure(figsize=(10, 5))
    xlabels = list(df_ratio.columns)
    x = np.arange(len(xlabels))
    for idx in df_ratio.index:
        plt.plot(x, df_ratio.loc[idx].values, marker="o", linewidth=2, label=idx)
    plt.xticks(x, xlabels)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(ncol=2, fontsize=9)
    savefig(outpath)

# ========== 6) 分卷 ==========
def assign_volumes(n_sections, n_vol=DEFAULT_N_VOLUMES):
    vol_ids = []
    for i in range(n_sections):
        v = int(i * n_vol / n_sections) + 1
        vol_ids.append(min(v, n_vol))
    return vol_ids

def build_volume_networks(sections, characters, outdir, mode="paragraph"):
    vol_ids = assign_volumes(len(sections), n_vol=DEFAULT_N_VOLUMES)

    vol_text = defaultdict(list)
    for (_, body), v in zip(sections, vol_ids):
        vol_text[v].append(body)

    rows = []
    for v in range(1, DEFAULT_N_VOLUMES + 1):
        units = []
        for sec_body in vol_text.get(v, []):
            units.extend(split_paragraphs(sec_body))

        Gv = build_cooccurrence_graph(units, characters, mode=mode)
        summ, dfm, _ = compute_network_metrics(Gv)

        vdir = os.path.join(outdir, f"vol_{v:02d}")
        ensure_dir(vdir)

        plot_network(Gv, os.path.join(vdir, "network.png"), title=f"第{v}卷人物关系网（共现，按社区着色）")
        dfm.to_csv(os.path.join(vdir, "node_metrics.csv"), index=False, encoding="utf-8-sig")
        graph_to_edge_table(Gv).to_csv(os.path.join(vdir, "edges.csv"), index=False, encoding="utf-8-sig")

        summ["volume"] = v
        rows.append(summ)

    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(os.path.join(outdir, "volume_network_summary.csv"), index=False, encoding="utf-8-sig")
    return df_summary

# ========== 7) 事件专题 ==========
def extract_event_units(paras, event_keywords):
    keys = [k.strip() for k in event_keywords if k.strip()]
    return [p for p in paras if any(k in p for k in keys)]

def nouns_for_wordcloud(txt, stopwords, characters_set):
    c = Counter()
    for w, flag in pseg.cut(txt):
        if len(w) <= 1:
            continue
        if w in stopwords:
            continue
        if w in characters_set:
            continue
        if flag.startswith("n"):
            c[w] += 1
    return c

def count_event_by_section(sections, event_keywords):
    keys = [k.strip() for k in event_keywords if k.strip()]
    counts = []
    for _, body in sections:
        cnt = sum(body.count(k) for k in keys)
        counts.append(cnt)
    return counts

def character_event_cooccur_counts(sections, characters, event_keywords):
    keys = [k.strip() for k in event_keywords if k.strip()]
    vol_ids = assign_volumes(len(sections), n_vol=DEFAULT_N_VOLUMES)

    vol_paras = defaultdict(list)
    for (_, body), v in zip(sections, vol_ids):
        vol_paras[v].extend(split_paragraphs(body))

    vol_cols = [f"Vol{v}" for v in range(1, DEFAULT_N_VOLUMES + 1)]
    mat = pd.DataFrame(0, index=characters, columns=vol_cols, dtype=int)

    for v in range(1, DEFAULT_N_VOLUMES + 1):
        for p in vol_paras.get(v, []):
            if not any(k in p for k in keys):
                continue
            for ch in characters:
                if canon_in_unit(ch, p):  #  alias-aware
                    mat.loc[ch, f"Vol{v}"] += 1
    return mat

def character_total_by_volume(sections, characters):
    vol_ids = assign_volumes(len(sections), n_vol=DEFAULT_N_VOLUMES)
    vol_cols = [f"Vol{v}" for v in range(1, DEFAULT_N_VOLUMES + 1)]
    mat = pd.DataFrame(0, index=characters, columns=vol_cols, dtype=int)

    for (_, body), v in zip(sections, vol_ids):
        for ch in characters:
            mat.loc[ch, f"Vol{v}"] += canon_count_in_text(ch, body)  #  alias-aware count
    return mat

def event_total_by_volume(sections, event_keywords):
    vol_ids = assign_volumes(len(sections), n_vol=DEFAULT_N_VOLUMES)
    vol_cols = [f"Vol{v}" for v in range(1, DEFAULT_N_VOLUMES + 1)]
    s = pd.Series(0, index=vol_cols, dtype=int)
    keys = [k.strip() for k in event_keywords if k.strip()]
    for (_, body), v in zip(sections, vol_ids):
        c = sum(body.count(k) for k in keys)
        s[f"Vol{v}"] += c
    return s

def run_event_module(txt, paras, sections, characters, outdir, event_keywords, stopwords):
    ensure_dir(outdir)
    characters_set = set(characters)

    hit_paras = extract_event_units(paras, event_keywords)
    with open(os.path.join(outdir, "event_paragraphs.txt"), "w", encoding="utf-8") as f:
        for p in hit_paras:
            f.write(p + "\n\n")

    hit_txt = "\n".join(hit_paras)
    wc_nouns = nouns_for_wordcloud(hit_txt, stopwords, characters_set)
    plot_wordcloud(wc_nouns, os.path.join(outdir, "event_wordcloud.png"),
                   title=f"事件关键词{event_keywords}：高频名词词云")

    sec_counts = count_event_by_section(sections, event_keywords)
    plot_event_count_by_section(sec_counts, os.path.join(outdir, "event_by_section.png"),
                                title=f"事件关键词{event_keywords}：在各小节出现次数")

    if sec_counts:
        peak_i = int(np.argmax(sec_counts))
        peak_title, peak_body = sections[peak_i]
        peak_wc = nouns_for_wordcloud(peak_body, stopwords, characters_set)
        plot_wordcloud(peak_wc, os.path.join(outdir, "event_peak_section_wordcloud.png"),
                       title=f"事件峰值小节：{peak_title}（名词词云）")

    co = character_event_cooccur_counts(sections, characters, event_keywords)
    total_char = character_total_by_volume(sections, characters)
    total_event = event_total_by_volume(sections, event_keywords)

    co_sum = co.sum(axis=1).sort_values(ascending=False)
    top_chars = list(co_sum.head(8).index)

    ratio_A = co.loc[top_chars].div(total_event.replace(0, np.nan), axis=1).fillna(0.0)
    ratio_B = co.loc[top_chars].div(total_char.loc[top_chars].replace(0, np.nan)).fillna(0.0)

    plot_lines(ratio_A, os.path.join(outdir, "event_ratioA_lines.png"),
               title="人物相对事件相关度（共现/该卷事件总次数）", ylabel="比例")
    plot_lines(ratio_B, os.path.join(outdir, "event_ratioB_lines.png"),
               title="事件在人物中心的分量（共现/该人物该卷出现次数）", ylabel="比例")

    plot_stacked_percentage(co.loc[top_chars], os.path.join(outdir, "event_stacked_pct.png"),
                            title="最相关人物：与事件共现次数在各卷的百分比分布")

    co.to_csv(os.path.join(outdir, "event_character_cooccur_by_volume.csv"), encoding="utf-8-sig")
    ratio_A.to_csv(os.path.join(outdir, "event_ratioA.csv"), encoding="utf-8-sig")
    ratio_B.to_csv(os.path.join(outdir, "event_ratioB.csv"), encoding="utf-8-sig")

# ========== 8) 主流程 ==========
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="输入txt路径")
    ap.add_argument("--outdir", default="out_knockout", help="输出目录")
    ap.add_argument("--stopwords", default=None, help="可选：停用词表路径")
    ap.add_argument("--event", default="强盛集团", help="事件关键词，逗号分隔：例 强盛集团,旧厂街,教育整顿")
    ap.add_argument("--mode", default=COOCCUR_MODE, choices=["paragraph","dialogue_like"],
                    help="构边方式：paragraph(稳健) 或 dialogue_like(更像对话段落)")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    stopwords = load_stopwords(args.stopwords)

    raw = read_text(args.input)
    txt = normalize_text(raw)
    paras = split_paragraphs(txt)
    sections = split_sections_by_chapter_markers(txt)

    # 人物表（已 alias 合并计数）
    characters, char_counts = build_character_list(
        txt, top_k=TOP_K_CHAR, min_total_freq=MIN_CHAR_TOTAL_FREQ, preset=PRESET_NAMES
    )

    with open(os.path.join(args.outdir, "characters.txt"), "w", encoding="utf-8") as f:
        for c in characters:
            f.write(c + "\n")

    # 1) 人物频次（不会再出现小龙/小虎/晓晨/小盛独立条目）
    plot_top_characters(char_counts, os.path.join(args.outdir, "top_characters.png"),
                        topn=min(15, len(characters)), title="Top角色出现次数（全书，别名已合并）")
    pd.DataFrame(char_counts.most_common(), columns=["character","count"])\
        .to_csv(os.path.join(args.outdir, "character_counts.csv"), index=False, encoding="utf-8-sig")

    # 2) 全文关系网（alias-aware）
    G = build_cooccurrence_graph(paras, characters, min_edge_weight=MIN_EDGE_WEIGHT, mode=args.mode)
    summ, dfm, _ = compute_network_metrics(G)

    plot_network(G, os.path.join(args.outdir, "full_network.png"),
                 title=f"全文人物关系网（共现，按社区着色，别名已合并，mode={args.mode}）")
    dfm.to_csv(os.path.join(args.outdir, "full_node_metrics.csv"), index=False, encoding="utf-8-sig")
    graph_to_edge_table(G).to_csv(os.path.join(args.outdir, "full_edges.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([summ]).to_csv(os.path.join(args.outdir, "full_network_summary.csv"),
                                index=False, encoding="utf-8-sig")

    # 3) 分卷动态网络
    build_volume_networks(sections, characters, args.outdir, mode=args.mode)

    # 4) 事件专题
    event_keywords = [e.strip() for e in args.event.split(",") if e.strip()]
    evdir = os.path.join(args.outdir, "event_module")
    run_event_module(txt, paras, sections, characters, evdir, event_keywords, stopwords)

    print("===== 完成！输出目录：", args.outdir)
    print("人物数（入网）：", len(characters))
    print("全文网络：节点", summ.get("n_nodes"), "边", summ.get("n_edges"),
          "社区数", summ.get("n_communities"))

if __name__ == "__main__":
    #  无参数就用默认：脚本同目录的 The Knockout.txt
    if len(sys.argv) == 1:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        default_input = os.path.join(script_dir, "The Knockout.txt")
        default_outdir = os.path.join(script_dir, "out_knockout")

        sys.argv += [
            "--input", default_input,
            "--outdir", default_outdir,
            "--event", "强盛集团,旧厂街,教育整顿,保护伞,专案组",
            "--mode", "paragraph"
        ]
    main()
