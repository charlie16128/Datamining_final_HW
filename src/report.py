"""Build the editable report from the artifacts of a completed experiment."""
from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from .common import FEATURES, LABEL_NAMES, METHODS, METHOD_NAMES, ROOT, config

REPORT_NAME = "K線型態與三日漲跌預測_期末報告.docx"
FONT = "PMingLiU"
TABLE_HEADER = "E6E6E6"


def set_font(fonts):
    for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme", "csTheme"):
        fonts.attrib.pop(qn(f"w:{attribute}"), None)
    for attribute in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{attribute}"), FONT)


def format_document(doc):
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = Inches(0.78)
    section.top_margin, section.bottom_margin = Inches(0.68), Inches(0.70)
    section.footer_distance = Inches(0.29)
    defaults = doc.styles.element.find(qn("w:docDefaults"))
    set_font(defaults.find(".//" + qn("w:rFonts")))
    for name, points in [("Normal", 11), ("Title", 26), ("Subtitle", 12), ("Heading 1", 20), ("Heading 2", 13)]:
        style = doc.styles[name]
        style.font.name = FONT
        style.font.size = Pt(points)
        style.font.color.rgb = RGBColor(0, 0, 0)
        set_font(style._element.get_or_add_rPr().rFonts)
    normal = doc.styles["Normal"].paragraph_format
    normal.line_spacing, normal.space_after = Pt(19), Pt(7)
    for name in ("Title", "Subtitle"):
        style = doc.styles[name]
        properties = style._element.get_or_add_pPr()
        border = properties.find(qn("w:pBdr"))
        if border is not None:
            properties.remove(border)
        style.font.italic = False
    title = doc.styles["Title"]
    title.font.bold = True
    title.paragraph_format.line_spacing = Pt(36)
    title.paragraph_format.space_after = Pt(13)
    title.paragraph_format.keep_with_next = True
    for name in ("Heading 1", "Heading 2"):
        style = doc.styles[name]
        style.font.bold = True
        style.paragraph_format.line_spacing = Pt(30 if name == "Heading 1" else 20)
        style.paragraph_format.space_before = Pt(9)
        style.paragraph_format.space_after = Pt(5)
    for name, points, line_height in [("Table text", 9.5, 16), ("Caption text", 9.4, 16)]:
        style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = doc.styles["Normal"]
        style.font.size = Pt(points)
        style.paragraph_format.line_spacing = Pt(line_height)
        style.paragraph_format.space_after = Pt(0 if name == "Table text" else 5)
    footer_style = doc.styles["Footer"]
    footer_style.font.name = FONT
    footer_style.font.color.rgb = RGBColor(0, 0, 0)
    set_font(footer_style._element.get_or_add_rPr().rFonts)
    footer = section.footer.paragraphs[0]
    footer.style = footer_style
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("第 ")
    run.font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    footer.add_run(" 頁").font.size = Pt(9)


def table(doc, headers, rows, widths, align_first=True):
    grid = doc.add_table(rows=1, cols=len(headers))
    grid.autofit = False
    grid.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, width in zip(grid.columns, widths):
        col.width = Inches(width)
    props = grid._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:color"), "D9D9D9")
        borders.append(b)
    props.append(borders)
    padding = OxmlElement("w:tblCellMar")
    for edge, value in [("top", "27"), ("bottom", "27"), ("left", "85"), ("right", "85")]:
        item = OxmlElement(f"w:{edge}")
        item.set(qn("w:w"), value)
        item.set(qn("w:type"), "dxa")
        padding.append(item)
    props.append(padding)
    for i, values in enumerate([headers, *rows]):
        row = grid.rows[0] if i == 0 else grid.add_row()
        tr_props = row._tr.get_or_add_trPr()
        tr_props.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr_props.append(OxmlElement("w:tblHeader"))
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.style = "Table text"
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 and align_first else WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(str(value))
            if i == 0:
                run.bold = True
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), TABLE_HEADER)
                cell._tc.get_or_add_tcPr().append(shade)
    return grid


def caption(doc, text):
    p = doc.add_paragraph(text, style="Caption text")
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    return p


def page(doc, heading):
    p = doc.add_heading(heading, level=1)
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_before = Pt(0)


def percent(value):
    return f"{value:.2%}"


def build(run, output):
    summary = json.loads((run / "summary.json").read_text())
    report_settings = config(run / "experiment.toml")
    best = summary["fixed"]
    metrics = {row["method"]: row for row in summary["metrics"]}
    trades = summary["backtests"]
    phases = summary["phases"]
    diagnostic = summary["anomaly_errors"]
    best_method = max(METHODS, key=lambda method: metrics[method]["macro_f1"])
    total_extremes = phases["test"]["classes"]["1"] + phases["test"]["classes"]["-1"]
    coverage = summary["coverage"]

    doc = Document()
    format_document(doc)
    doc.core_properties.title = "K 線型態與三日漲跌預測"
    doc.core_properties.subject = "資料探勘個人期末專題"
    doc.core_properties.author = ""
    doc.add_paragraph("資料探勘個人期末專題", style="Subtitle")
    doc.add_paragraph("K 線型態與三日漲跌預測", style="Title")
    doc.add_paragraph("姓名 ____________________    學號 ____________________")
    doc.add_heading("摘要", level=1)
    doc.add_paragraph(
        f"本研究以十檔台股的日行情預測同一檔股票三個交易日後的漲跌，"
        f"比較相似度基準法、A 關聯規則與 D 異常偵測。共同測試集有 {phases['test']['evaluated']:,} 筆，"
        f"盤整占 {percent(phases['test']['classes']['0'] / phases['test']['evaluated'])}。"
        f"{METHOD_NAMES[best_method]}的 Macro-F1 最高，為 {metrics[best_method]['macro_f1']:.3f}。"
        f"D 的做多回測完成 {trades['anomaly']['completed_trades']} 筆交易，扣成本後累積報酬為 "
        f"{percent(trades['anomaly']['net_return'])}。此結果顯示，改善三類辨識後，仍須透過實際的進出場規則檢驗交易表現。"
    )
    caption(doc, "共同測試集的分類與回測摘要")
    table(doc, ["方法", "Accuracy", "Macro-F1", "完成交易", "扣成本報酬"],
          [[METHOD_NAMES[k], percent(metrics[k]["accuracy"]), f"{metrics[k]['macro_f1']:.3f}",
            trades[k]["completed_trades"], percent(trades[k]["net_return"])] for k in METHODS],
          [1.98, 1.18, 1.21, 1.22, 1.35])
    doc.add_heading("研究動機", level=2)
    doc.add_paragraph(
        "K 線同時包含當日價格區間、收盤方向和量能變化。其中某些組合可能對後續大幅漲跌有資訊，"
        "但多數交易日落在盤整類，單看準確率容易高估模型的實用性。"
        "本研究以各類召回率和 Macro-F1 檢查極端行情的辨識，再使用同一套交易規則衡量成本後結果。"
    )
    doc.add_paragraph(
        "相似度基準法檢查新樣本是否接近有代表性的歷史型態。"
        "關聯規則便於追查觸發預測的條件。異常偵測可分別檢查一般與異常走勢的區分，以及方向判斷的錯誤。"
    )
    doc.add_heading("預測任務", level=2)
    doc.add_paragraph(
        "每列樣本代表一檔股票在交易日 t 收盤後的預測。以 t+3 收盤價相對 t 收盤價的報酬分成大漲、盤整和大跌。"
        "三法使用相同股票、日期、真實標籤和特徵定義。"
    )

    page(doc, "資料來源與時間切分")
    source = pd.read_csv(run / "source_coverage.csv").set_index("ticker")
    counts = pd.read_csv(run / "samples_by_stock.csv").set_index("ticker")
    doc.add_paragraph(
        f"使用 yfinance 下載 Yahoo Finance 日 OHLCV、現金股利與拆股欄位，日期從 {report_settings['start']} 至 "
        f"{summary['session_end']}。下載設定 auto_adjust=False，未將現金股利反映至 OHLC。"
        "Yahoo 價格仍可能按拆股換算。以臺灣證券交易所市場成交資訊 FMTQIK 建立實際交易日序列。"
    )
    caption(doc, "各股票的選樣理由與樣本清理結果")
    stock_rows = []
    for ticker, selection in report_settings["stocks"].items():
        row = counts.loc[ticker]
        excluded = row[["window_or_phase_boundary", "missing_or_invalid_quote", "corporate_action_in_window"]].sum()
        stock_rows.append([
            f"{ticker[:4]} {selection.replace('｜', '／')}", f"{source.loc[ticker, 'source_rows']:,}",
            f"{row.kept + excluded:,}", f"{excluded:,}", f"{row.kept:,}",
        ])
    table(doc, ["股票與產業", "來源列數", "候選列數", "排除", "保留"], stock_rows,
          [2.88, 1.07, 1.07, .96, .96])
    doc.add_paragraph(
        "候選列數以市場交易日和預測區間計算。先排除結果跨區段或視窗超界，其次排除必要行情缺漏或不合理，"
        "最後排除視窗觸及股利或拆股事件。此優先序讓同一筆只計一次。停牌或來源缺漏保留在日曆上，"
        "所以 t+3 以實際市場第三個交易日定位。"
    )
    caption(doc, "有效樣本的日期及類別分布")
    table(doc, ["時段", "有效預測日期", "大漲", "盤整", "大跌", "合計"],
          [[label, f"{value['start']} 至 {value['end']}", f"{value['classes']['1']:,}",
            f"{value['classes']['0']:,}", f"{value['classes']['-1']:,}", f"{value['evaluated']:,}"]
           for label, value in zip(["訓練", "驗證", "測試"], phases.values())],
          [.64, 2.85, .82, .91, .82, .90])
    exclusions = {key: sum(phase["exclusions"].get(key, 0) for phase in phases.values()) for key in (
        "window_or_phase_boundary", "missing_or_invalid_quote", "corporate_action_in_window",
    )}
    doc.add_paragraph(
        f"全期間共排除邊界 {exclusions['window_or_phase_boundary']:,} 筆、"
        f"缺漏或不合理行情 {exclusions['missing_or_invalid_quote']:,} 筆、"
        f"公司行動 {exclusions['corporate_action_in_window']:,} 筆。"
        "訓練期建立標準化參數、切點與模型，驗證期選參，固定設定後才評估測試期。"
        "新區段的特徵可用先前已知行情，目標日期必須落在同一區段。"
    )

    page(doc, "K 線特徵與標籤")
    doc.add_paragraph(
        "O、H、L、C、V 分別指當日開盤、最高、最低、收盤和成交量。MV5 是含當日的五日平均成交量。"
        "特徵視窗最遠使用 t−7，預測過程只讀 t 或更早的資料。"
    )
    check = pd.read_csv(run / "feature_check.csv")
    definitions = [
        ("上影線", "[H − max(O, C)] ÷ C × 100"),
        ("下影線", "[min(O, C) − L] ÷ C × 100"),
        ("實體", "(C − O) ÷ C × 100"),
        ("前一日上影線", "F1(t−1)"),
        ("前一日下影線", "F2(t−1)"),
        ("前一日實體", "F3(t−1)"),
        ("開盤跳空", "[O − C(t−1)] ÷ C × 100"),
        ("收盤變化", "[C − C(t−1)] ÷ C × 100"),
        ("相對成交量", "(V − MV5) ÷ V"),
        ("前期趨勢", "[C(t−2) − C(t−7)] ÷ C(t−7)"),
    ]
    hand = summary["hand_sample"]
    caption(doc, f"公式與真實樣本核對　{hand['ticker']}　{hand['date']}")
    table(doc, ["特徵", "計算方式", "單筆核算", "管線輸出"],
          [[f"{row.feature} {name}", formula, f"{row.arithmetic_check:.6f}", f"{row.pipeline:.6f}"]
           for row, (name, formula) in zip(check.itertuples(index=False), definitions)],
          [1.67, 2.78, 1.25, 1.24])
    doc.add_paragraph(
        "真實樣本以獨立的單筆算式核對，十項數值均與批次輸出一致。"
        "說明書範例另外以 3、1、2、0.1、0.5、1、−1、1、0.25、0.02 驗證十個欄位。"
    )
    doc.add_heading("三日報酬的分類", level=2)
    doc.add_paragraph(
        "三日報酬 R = C(t+3) ÷ C(t) − 1。R > +5% 為大漲，R < −5% 為大跌，"
        "−5% 到 +5%（含兩端）歸盤整。以同尺度整數比較價格可避免浮點邊界誤差。"
        "起始收盤價為 100 元時，106、105、95、94 元分別得到大漲、盤整、盤整、大跌。"
    )
    doc.add_heading("資料可用時間", level=2)
    doc.add_paragraph(
        "模型特徵從 t 收盤時可取得的視窗產出。t+3 價格、報酬及標籤另存。"
        "在 t 還無法知道的行情缺漏或公司行動用於事後確認分類樣本，回測仍依據當時可建立的訊號和共同成交規則。"
    )

    page(doc, "三種預測方法與驗證結果")
    doc.add_heading("相似度基準法", level=2)
    b, a, d = [best[key] for key in METHODS]
    doc.add_paragraph(
        "以訓練集逐欄標準化，使用歐氏距離。對訓練中的大漲、大跌候選，排除自身後找半徑內至少三筆近鄰，"
        "並計入盤整近鄰。近鄰平均三日報酬達對應的 +2% 或 −2% 才保留型態。"
        "預測採門檻內最近的合格型態，沒有匹配或異方向同距離時判盤整。"
        f"驗證集選定半徑 {b['radius']:.1f}。大漲候選 {b['candidate_up']} 筆保留 {b['retained_up']} 筆，"
        f"大跌候選 {b['candidate_down']} 筆保留 {b['retained_down']} 筆。"
    )
    doc.add_heading("A 關聯規則", level=2)
    doc.add_paragraph(
        "用訓練集三分位數將十個特徵分成 B1、B2、B3，切點歸入較低的一箱。"
        "FP-Growth 由一至三項特徵條件找後件為單一類別的規則。"
        f"驗證選出的最低支持度為 {percent(a['min_support'])}、最低信賴度為 {percent(a['min_confidence'])}，"
        f"保留提升度大於 1 的 {a['rule_count']:,} 條規則。"
        "多規則命中時依提升度、支持度、信賴度及固定順序選擇，無命中判盤整。"
    )
    cuts = json.loads((run / "association_bin_edges.json").read_text())
    cut_rows = []
    for left, right in zip(FEATURES[:5], FEATURES[5:]):
        cut_rows.append([left, *[f"{v:.4f}" for v in cuts[left]], right, *[f"{v:.4f}" for v in cuts[right]]])
    caption(doc, "訓練期分箱切點　顯示到小數第四位")
    table(doc, ["特徵", "切點一", "切點二", "特徵", "切點一", "切點二"], cut_rows,
          [.83, 1.32, 1.32, .83, 1.32, 1.32])
    doc.add_heading("D 異常偵測", level=2)
    doc.add_paragraph(
        f"用訓練期盤整樣本擬合 LOF，以 −score_samples 作異常分數。驗證選擇 {d['neighbors']} 個近鄰，"
        f"門檻為驗證期盤整分數的第 {d['normal_score_quantile'] * 100:.0f} 百分位，數值 {d['threshold']:.4f}。"
        "低於門檻判盤整，通過門檻後用訓練期真實大漲、大跌樣本擬合的類別平衡邏輯斯迴歸判方向。"
        "大漲機率大於 0.5 時判大漲，否則判大跌。候選近鄰數和各門檻的表現保存在實驗結果。"
    )
    caption(doc, "各法選定設定在驗證集的 Macro-F1")
    table(doc, ["方法", "基準法", "A 關聯規則", "D 異常偵測"],
          [["驗證 Macro-F1", *[f"{best[method]['macro_f1']:.3f}" for method in METHODS]]],
          [1.72, 1.74, 1.74, 1.74])

    page(doc, "混淆矩陣與分類指標")
    doc.add_paragraph(
        f"三法共用 {phases['test']['evaluated']:,} 筆樣本。矩陣的列是真實類別、欄是預測類別，"
        "每一格為筆數。各矩陣對角線加總即為正確預測數。"
    )
    metric_rows = []
    for method in METHODS:
        matrix = pd.read_csv(run / f"{method}_confusion.csv")
        caption(doc, f"{METHOD_NAMES[method]}混淆矩陣")
        table(doc, ["真實＼預測", "大漲", "盤整", "大跌", "實際總數"],
              matrix.values.tolist(), [1.88, 1.20, 1.20, 1.20, 1.46])
        details = pd.read_csv(run / f"{method}_class_metrics.csv")
        scores = [f"{row.precision:.3f} / {row.recall:.3f} / {row.f1:.3f}"
                  for row in details.itertuples(index=False)]
        metric_rows.append([METHOD_NAMES[method], *scores])
    caption(doc, "各類指標由左至右為 Precision、Recall、F1")
    table(doc, ["方法", "大漲", "盤整", "大跌"], metric_rows,
          [1.75, 1.73, 1.73, 1.73])
    doc.add_paragraph(
        "Accuracy 為答對比例，Macro-F1 為三類 F1 的等權平均。"
        "某類完全沒有預測時，Precision 與 F1 記為 0。整體指標列於報告首頁。"
    )

    page(doc, "規則覆蓋與錯判分析")
    doc.add_heading("A 關聯規則的測試命中率", level=2)
    rules = pd.read_csv(run / "association_rule_examples.csv")
    rule_rows = [
        [f"{r.rule_id} {LABEL_NAMES[r.label]}\n{r.conditions}", percent(r.support), percent(r.confidence), f"{r.lift:.3f}",
         f"{r.test_hits}/{r.test_matches}", "無樣本" if pd.isna(r.test_hit_rate) else percent(r.test_hit_rate)]
        for r in rules.itertuples(index=False)
    ]
    caption(doc, "訓練期依類別與提升度選出的代表規則")
    table(doc, ["規則與前件", "支持度", "信賴度", "提升度", "命中／符合", "測試命中率"],
          rule_rows, [2.48, .85, .88, .72, 1.00, 1.01])
    all_rules = pd.read_csv(run / "association_rules.csv")
    class_counts = all_rules.label.value_counts()
    rule_description = "、".join(f"{LABEL_NAMES[label]} {class_counts.get(label, 0):,} 條" for label in (1, 0, -1))
    doc.add_paragraph(
        f"最終規則庫按後件分類有{rule_description}。"
        f"測試集 {coverage['association']['no_match']} 筆無規則而回退盤整。"
        f"{total_extremes:,} 筆真實大幅漲跌中，另有 {coverage['association']['actual_extreme_with_flat_rule']} 筆雖符合規則，"
        f"仍得到盤整預測。基準法則有 {coverage['baseline']['no_match']:,} 筆找不到型態，"
        f"其中包含 {coverage['baseline']['no_match_actual_extreme']} 筆大幅漲跌。"
    )
    doc.add_heading("D 異常偵測的兩階段錯誤", level=2)
    tuning = pd.read_csv(run / "anomaly_validation.csv")
    tuning = tuning.loc[tuning.neighbors.eq(d["neighbors"])].sort_values("normal_score_quantile")
    caption(doc, f"LOF 使用 {d['neighbors']} 個近鄰時的門檻比較")
    threshold_cols = [f"{q * 100:.0f}%" for q in tuning.normal_score_quantile]
    numeric_width = (6.94 - 1.48) / len(threshold_cols)
    table(doc, ["盤整分位", *threshold_cols],
          [["異常門檻", *[f"{v:.3f}" for v in tuning.threshold]],
           ["驗證 Macro-F1", *[f"{v:.3f}" for v in tuning.macro_f1]]],
          [1.48, *([numeric_width] * len(threshold_cols))])
    caption(doc, "異常門檻與方向模型在測試期的錯誤")
    table(doc, ["階段", "錯誤", "筆數與分母"],
          [
              ["異常門檻", "真實大漲未通過", f"{diagnostic['missed_up']} / {phases['test']['classes']['1']}"],
              ["異常門檻", "真實大跌未通過", f"{diagnostic['missed_down']} / {phases['test']['classes']['-1']}"],
              ["異常門檻", "真實盤整卻被標為異常", f"{diagnostic['false_alarm_flat']} / {phases['test']['classes']['0']:,}"],
              ["方向判斷", "通過門檻的真實大漲或大跌被判反",
               f"{diagnostic['wrong_direction']} / {diagnostic['directional_passed']}"],
          ], [1.25, 4.00, 1.69])
    cases = summary["examples"]
    for item in cases:
        if item["reason"].startswith("D 第一階段"):
            score = item["anomaly"]["anomaly_score"]
            doc.add_paragraph(
                f"{item['ticker']} 在 {item['signal_date']} 的三日報酬為 {percent(item['return_3d'])}。"
                f"D 的異常分數 {score:.3f} 低於 {d['threshold']:.3f}，因此在第一階段被判為盤整。"
            )
        if item["reason"].startswith("D 第二階段"):
            diag = item["anomaly"]
            doc.add_paragraph(
                f"{item['ticker']} 在 {item['signal_date']} 的三日報酬為 {percent(item['return_3d'])}。"
                f"異常分數 {diag['anomaly_score']:.3f} 通過門檻，方向模型的大漲機率為 "
                f"{percent(diag['up_probability'])}，因此判成大跌。"
                f"基準法無型態匹配，A 命中盤整規則 {item['association']['rule_id']}。"
            )

    page(doc, "回測結果與研究限制")
    doc.add_paragraph(
        "起始資金為新台幣 100 萬元，平均分配給十檔股票。收盤後預測大漲且無持倉時，下個交易日以開盤價買入整股，"
        "在 t+3 收盤賣出。同一檔持有期間忽略重複訊號。買賣各計 0.1425% 手續費，賣出另扣 0.3% 證交稅。"
    )
    caption(doc, f"共同回測規則下的淨值表現　每法使用 {trades['baseline']['signal_rows']:,} 筆當日可得訊號")
    table(doc, ["方法", "大漲訊號", "完成交易", "扣成本報酬", "最大回撤"],
          [[METHOD_NAMES[k], trades[k]["up_signals"], trades[k]["completed_trades"],
            percent(trades[k]["net_return"]), percent(trades[k]["max_drawdown"])] for k in METHODS],
          [1.87, 1.20, 1.20, 1.37, 1.30])
    caption(doc, "每日淨值相對起始資金的變化")
    doc.add_picture(str(run / "nav_comparison.png"), width=Inches(6.72))
    chart_paragraph = doc.paragraphs[-1]
    chart_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    chart_paragraph.paragraph_format.line_spacing = 1.0
    doc.add_paragraph(
        f"A 發出 {trades['association']['up_signals']} 筆大漲訊號，完成 {trades['association']['completed_trades']} 筆交易。"
        "D 的分類表現仍須搭配進場方向的錯判解讀。分類報酬從 t 收盤起算，模擬買入價則是 t+1 開盤，"
        "所以同一個三日標籤不能直接等同於可實現交易報酬。"
    )
    doc.add_paragraph(
        "回測以日行情近似成交，未計額外滑價、最低手續費或漲跌停排隊。持倉的現金股利以除息日入帳近似，"
        "測試期間無拆股事件。十檔皆為全期可取得的上市股，研究結果受選股、測試期間與資料缺漏影響。"
    )

    page(doc, "研究反思與資料來源")
    doc.add_heading("研究反思", level=2)
    doc.add_paragraph(
        f"盤整占測試集的 {percent(phases['test']['classes']['0'] / phases['test']['evaluated'])}，"
        f"而 A 的準確率為 {percent(metrics['association']['accuracy'])}。"
        "若只看準確率，複製市場最常見的結果就可能看似有效。"
        "我會把極端行情的召回率併入模型比較，確認命中率來自哪些類別。"
    )
    doc.add_paragraph(
        f"D 的異常門檻能攔下部分盤整樣本，但進入第二階段的 {diagnostic['directional_passed']:,} 筆"
        f"真實大幅漲跌中，有 {diagnostic['wrong_direction']:,} 筆方向判反。"
        "若在新資料延伸實驗，我會先檢查方向模型的校準，並在新的驗證期間評估不同交易觸發門檻。"
        "這樣可分別檢驗有多少錯誤來自異常辨識，以及有多少來自方向判斷。"
    )
    doc.add_heading("可重現性", level=2)
    doc.add_paragraph(
        f"本次執行版本為 {summary['run_id']}。程式使用 Python 3.12、yfinance {summary['package_versions']['yfinance']}、"
        f"scikit-learn {summary['package_versions']['scikit-learn']} 與 mlxtend {summary['package_versions']['mlxtend']}。"
        "資料存取方式、固定套件版本、驗證候選表、三法的逐筆判定和各類分數可由專案的 README 查閱。"
    )
    doc.add_heading("引用來源", level=2)
    for item in [
        "課程資料。個人期末專題說明書〈K 線型態與三日漲跌預測〉。",
        "Yahoo Finance 日行情與公司行動。https://finance.yahoo.com/",
        "臺灣證券交易所市場成交資訊 FMTQIK。https://www.twse.com.tw/zh/trading/historical/fmtqik.html",
        "mlxtend FP-Growth。https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/fpgrowth/",
        "scikit-learn Local Outlier Factor 與 Logistic Regression。https://scikit-learn.org/stable/",
        "專案與實驗產物。https://github.com/charlie16128/Datamining_final_HW",
    ]:
        doc.add_paragraph(item)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.docx")
    doc.save(temporary)
    temporary.replace(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "deliverables" / REPORT_NAME)
    args = parser.parse_args()
    build(args.run, args.output)


if __name__ == "__main__":
    main()
