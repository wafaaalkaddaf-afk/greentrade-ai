"""Generate PDF and PowerPoint submission files from project metrics."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]


def _read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _styled_table(
    rows: list[list[str]],
    col_widths: list[float],
    right_align_from: int | None = 1,
) -> Table:
    header_left = ParagraphStyle(
        "TblHeadL", fontName="Helvetica-Bold", fontSize=8.5, leading=10.5,
        textColor=colors.white, alignment=TA_LEFT,
    )
    header_right = ParagraphStyle(
        "TblHeadR", fontName="Helvetica-Bold", fontSize=8.5, leading=10.5,
        textColor=colors.white, alignment=TA_RIGHT,
    )
    cell_left = ParagraphStyle(
        "TblCellL", fontName="Helvetica", fontSize=8.3, leading=10.5,
        textColor=colors.HexColor("#1e293b"), alignment=TA_LEFT,
    )
    cell_right = ParagraphStyle(
        "TblCellR", fontName="Helvetica", fontSize=8.3, leading=10.5,
        textColor=colors.HexColor("#1e293b"), alignment=TA_RIGHT,
    )

    formatted = []
    for r_idx, row in enumerate(rows):
        out_row = []
        for c_idx, val in enumerate(row):
            is_right = right_align_from is not None and c_idx >= right_align_from
            if r_idx == 0:
                st = header_right if is_right else header_left
            else:
                st = cell_right if is_right else cell_left
            safe_text = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
            out_row.append(Paragraph(safe_text, st))
        formatted.append(out_row)

    table = Table(formatted, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b4332")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7f5")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def _draw_page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(18 * mm, 11 * mm, "AIE231 Neural Networks Course Project | GreenTrade AI")
    canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf():
    report_dir = ROOT / "report"
    report_dir.mkdir(exist_ok=True)
    pdf_path = report_dir / "technical_report.pdf"

    prep = json.loads((ROOT / "outputs" / "preprocessing_report.json").read_text(encoding="utf-8"))
    baselines_val = _read_csv_rows(ROOT / "experiments" / "baseline_results_reproduced.csv")
    phase3_rows = _read_csv_rows(ROOT / "experiments" / "phase3_experiment_log.csv")
    phase4_rows = _read_csv_rows(ROOT / "experiments" / "phase4_experiment_log.csv")
    p4_by_id = {r["run_id"]: r for r in phase4_rows}
    tape = json.loads((ROOT / "outputs" / "neural" / "gradient_tape_results.json").read_text(encoding="utf-8"))
    clip = json.loads((ROOT / "outputs" / "neural" / "gradient_clipping_results.json").read_text(encoding="utf-8"))
    test = json.loads((ROOT / "experiments" / "test_results.json").read_text(encoding="utf-8"))
    worst20 = _read_csv_rows(ROOT / "experiments" / "test_worst_20.csv")
    deploy = json.loads((ROOT / "experiments" / "deployment_metrics.json").read_text(encoding="utf-8"))

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=13.5,
        textColor=colors.HexColor("#334155"),
        alignment=TA_CENTER,
        spaceAfter=12,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#1b4332"),
        spaceBefore=12,
        spaceAfter=5,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=10.8,
        leading=13.5,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=10,
        leading=13.6,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=5,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=11.5,
        textColor=colors.HexColor("#475569"),
        fontName="Helvetica-Bold",
        spaceBefore=5,
        spaceAfter=4,
    )

    page_w = A4[0] - 36 * mm
    story = [
        Paragraph("GreenTrade AI: 24-Hour Steel-Plant Electricity Forecasting", title_style),
        Paragraph(
            "AIE231 Neural Networks Technical Report | Alamein International University<br/>"
            "Team: Wafaa, Mariam, Donia Ali, Menna Allah Ahmed, Rodina Hassan",
            subtitle_style,
        ),
    ]

    # 1. Abstract
    test_summary = test["test_summary"]
    ensemble_row = next(r for r in test["baselines_and_final"] if "ensemble" in r["model"].lower())
    ridge_test = next(r for r in test["baselines_and_final"] if "Ridge" in r["model"])
    naive_test = next(r for r in test["baselines_and_final"] if "Seasonal" in r["model"])
    imp_ridge = (1.0 - ensemble_row["MAE"] / ridge_test["MAE"]) * 100.0
    imp_naive = (1.0 - ensemble_row["MAE"] / naive_test["MAE"]) * 100.0

    story.extend([
        Paragraph("1. Abstract", h1_style),
        Paragraph(
            f"GreenTrade AI is a 24-hour electricity-forecasting decision-support pipeline for industrial "
            f"steel operations built in TensorFlow/Keras. Using the UCI Steel Industry Energy Consumption "
            f"dataset ({prep['dataset_rows']:,} 15-minute readings over one year), the system predicts the next "
            f"96 steps (24 hours) of <b>Usage_kWh</b> from the preceding 96 observations across 11 leak-free "
            f"historical and deterministic calendar channels. We compare three baselines (Seasonal Naive, "
            f"Last Value, and Ridge Regression) against SimpleRNN, LSTM, and GRU architectures, then run "
            f"controlled one-factor hyperparameter tuning and six ablation studies on the validation split. "
            f"The selected 128-unit LSTM (learning rate 0.003, Adam, clipnorm 1.0) trained across three seeds "
            f"(42, 43, 44) achieves {test_summary['MAE_mean']:.4f} &plusmn; {test_summary['MAE_std']:.4f} kWh "
            f"held-out test MAE, while the three-seed ensemble reaches <b>{ensemble_row['MAE']:.4f} kWh MAE</b>, "
            f"{ensemble_row['RMSE']:.4f} kWh RMSE, and {ensemble_row['R2']:.4f} R&sup2;, improving test MAE by "
            f"{imp_ridge:.2f}% over Ridge Regression and {imp_naive:.2f}% over Seasonal Naive.",
            body_style,
        ),
    ])

    # 2. Introduction and Problem Statement
    story.extend([
        Paragraph("2. Introduction and Problem Statement", h1_style),
        Paragraph(
            "<b>Problem formulation:</b> Steel plant operations planners and energy managers need a next-day "
            "electricity load forecast before production shifts begin. Today, operators observe consumption "
            "only retrospectively when billing statements arrive. Under-forecasting leads to unexpected "
            "peak-demand charges and unplanned load shedding, whereas over-forecasting triggers unnecessary "
            "production rescheduling and misallocated energy-saving targets.",
            body_style,
        ),
        Paragraph(
            "<b>Task &amp; metric justification:</b> Each sample maps an input window of shape <code>(96, 11)</code> "
            "(24 hours of 15-minute readings) directly to a 96-step horizon <code>(96,)</code> of future "
            "<code>Usage_kWh</code>. Direct multi-output prediction avoids the error accumulation of 96-step "
            "recursive rollouts. Models are trained with scaled Mean Squared Error (MSE) loss and a linear "
            "output layer for unconstrained regression. <b>Mean Absolute Error (MAE) in kWh</b> is the primary "
            "evaluation metric because it expresses average forecast error directly in physical billing units "
            "without being dominated by isolated spikes. Root Mean Squared Error (RMSE, in kWh) and "
            "R&sup2; are reported as secondary metrics to expose severe peak-load misses.",
            body_style,
        ),
    ])

    # 3. Dataset and Exploratory Analysis
    story.extend([
        Paragraph("3. Dataset and Exploratory Analysis", h1_style),
        Paragraph(
            f"We use the public UCI Steel Industry Energy Consumption dataset (ID 851, CC BY 4.0), containing "
            f"{prep['dataset_rows']:,} rows and {prep['raw_columns']} raw columns spanning "
            f"{prep['date_min']} to {prep['date_max']} after timestamp correction. Validation confirmed zero "
            f"missing cells, zero duplicate rows, and uniform 15-minute spacing. Notably, 365 midnight rows "
            f"(<code>NSM == 0</code>) in the raw CSV carry the date of the ending day and were shifted by +1 day "
            f"to preserve strict 15-minute chronology (verified 100% consistent with <code>NSM</code>). "
            f"Exploratory analysis revealed nine concrete findings that determined our design (Table 1).",
            body_style,
        ),
        Paragraph("Table 1: Key EDA findings and resulting modeling decisions.", caption_style),
    ])
    eda_rows = [
        ["#", "EDA Finding (Evidence)", "Modeling Decision"],
        ["1", "35,040 rows, 0 missing cells, 0 duplicates, uniform 15-min steps", "No imputation needed; build contiguous 96-step windows"],
        ["2", "Usage_kWh is right-skewed (skew 1.20, median 4.57, mean 27.39 kWh)", "Retain 328 IQR peaks (0.936%) as real operation; use MAE + RMSE"],
        ["3", "Strong diurnal cycle (mean 5.2 kWh at 00-05h vs 47.8 kWh at 08-17h)", "Include cyclic hour_sin/hour_cos and 24 h (96-step) input"],
        ["4", "Weekday vs weekend gap (33.6 kWh weekdays vs 11.8 kWh weekends)", "Add cyclic dow_sin/dow_cos and binary is_weekend"],
        ["5", "Autocorrelation: lag 1 = 0.91, lag 96 = 0.61, lag 672 = 0.68", "Use tomorrow=today baseline; note weekly cycle as future fix"],
        ["6", "CO2(tCO2) correlates 0.988 with Usage_kWh; reactive power 0.90", "Keep strictly inside past input window; run calendar ablation"],
        ["7", "Load_Type is derived from consumption level (not known ahead)", "Exclude Load_Type, NSM, WeekStatus, Day_of_week from inputs"],
        ["8", "Mean usage shifts by split (train 28.70, val 24.07, test 24.59 kWh)", "Use chronological 70/15/15 split; fit scalers on train only"],
        ["9", "365 midnight rows (NSM=0) are stamped with the ending day's date", "Shift NSM=0 timestamps +1 day in load_and_validate()"],
    ]
    story.append(_styled_table(eda_rows, [page_w * 0.06, page_w * 0.49, page_w * 0.45], right_align_from=None))
    story.append(Paragraph(
        "Table 2 summarizes the exact 11 model input channels and 4 excluded raw columns verified against "
        "<code>configs/config.yaml</code> and <code>src/data.py</code>.",
        body_style,
    ))
    feat_rows = [
        ["Group", "Columns", "Count", "Leakage & Scaling Treatment"],
        ["Historical Numeric", "Usage_kWh, Lagging/Leading Reactive Power, CO2(tCO2), Lagging/Leading Power Factor", "6", "Past <= t only; train-only StandardScaler"],
        ["Deterministic Calendar", "hour_sin, hour_cos, dow_sin, dow_cos, is_weekend", "5", "Computed from corrected timestamp; unscaled"],
        ["Excluded Raw Columns", "Load_Type, NSM, WeekStatus, Day_of_week", "4", "Load_Type leaks future load; others replaced"],
    ]
    story.append(KeepTogether([
        Paragraph("Table 2: Input feature specification and leakage controls.", caption_style),
        _styled_table(feat_rows, [page_w * 0.22, page_w * 0.40, page_w * 0.08, page_w * 0.30], right_align_from=None),
    ]))

    # 4. Methodology
    story.extend([
        Paragraph("4. Methodology: Preprocessing, Baselines, and Architectures", h1_style),
        Paragraph("4.1 Leak-Free Preprocessing and Chronological Splitting", h2_style),
        Paragraph(
            f"The series is split chronologically into 70% training ({prep['split_rows']['train']:,} rows, "
            f"{prep['splits']['train']['sequences']:,} windows at stride 1), 15% validation "
            f"({prep['split_rows']['validation']:,} rows, {prep['splits']['validation']['sequences']} non-overlapping "
            f"windows at stride 96), and 15% held-out test ({prep['split_rows']['test']:,} rows, "
            f"{prep['splits']['test']['sequences']} non-overlapping windows at stride 96). No shuffling occurs "
            f"before splitting, and windows never cross split boundaries. Two StandardScalers (for Usage_kWh and "
            f"the 5 remaining numeric channels) are fitted exclusively on training rows (target mean "
            f"{prep['target_scaler_mean']:.3f} kWh, std {prep['target_scaler_scale']:.3f} kWh); the 5 calendar "
            f"channels remain in their natural [-1, 1] and {{0, 1}} ranges.",
            body_style,
        ),
        Paragraph("4.2 Benchmark Baselines", h2_style),
        Paragraph(
            "Three benchmark baselines were evaluated on the 53 validation windows before deep modeling (Table 3). "
            "Ridge Regression (alpha = 1.0 on flattened 96x11 = 1,056 inputs, 101,472 parameters) is the "
            "strongest baseline at 12.5801 kWh validation MAE, outperforming Seasonal Naive (15.4546 kWh) and "
            "Last Value (31.0561 kWh).",
            body_style,
        ),
        Paragraph("Table 3: Baseline validation performance (53 non-overlapping target blocks, original kWh).", caption_style),
    ])
    bl_rows = [["Baseline Model", "Val MAE (kWh)", "Val RMSE (kWh)", "Val R2"]]
    for r in baselines_val:
        bl_rows.append([
            r["model"],
            f"{float(r['MAE_kWh']):.4f}",
            f"{float(r['RMSE_kWh']):.4f}",
            f"{float(r['R2']):.4f}",
        ])
    story.append(_styled_table(bl_rows, [page_w * 0.46, page_w * 0.18, page_w * 0.18, page_w * 0.18]))

    story.extend([
        Paragraph("4.3 Neural Architectures, Layer Shapes, Hand Parameter Counts, and Justifications", h2_style),
        Paragraph(
            "All three recurrent models share a uniform four-layer architecture (Table 4) so comparisons isolate "
            "the recurrent cell mechanism. <b>Design justifications:</b> (1) <i>tanh</i> is zero-centered and "
            "bounded in [-1, 1], preventing unbounded hidden-state growth over 96 steps, whereas a <i>linear</i> "
            "output layer allows unconstrained kWh regression under MSE loss; (2) 64 units provide a balanced "
            "initial capacity against 24,337 training windows; (3) <i>Dropout(0.2)</i> and "
            "<i>EarlyStopping(patience=10, monitor='val_loss', restore_best_weights=True)</i> limit overfitting; "
            "(4) LSTM/GRU gating plus Adam <code>clipnorm=1.0</code> control vanishing and exploding gradients. "
            "Table 5 verifies every hand-computed parameter count against Keras <code>model.summary()</code>.",
            body_style,
        ),
        Paragraph("Table 4: Layer-by-layer architecture and output shapes for SimpleRNN, LSTM, and GRU.", caption_style),
    ])
    arch_rows = [
        ["Layer", "Configuration", "Output Shape", "Role"],
        ["Input", "96 past steps x 11 channels", "(None, 96, 11)", "6 numeric history + 5 calendar features"],
        ["Recurrent", "SimpleRNN / LSTM / GRU (units=64, tanh)", "(None, 64)", "Summarizes 24 h temporal dynamics"],
        ["Dropout", "rate = 0.2 (training only)", "(None, 64)", "Regularizes recurrent representation"],
        ["Dense", "units = 96, activation = linear", "(None, 96)", "Direct 24 h Usage_kWh regression"],
    ]
    story.append(_styled_table(arch_rows, [page_w * 0.14, page_w * 0.34, page_w * 0.18, page_w * 0.34], right_align_from=None))
    story.append(Paragraph("Table 5: Hand-computed parameter counts vs Keras model.summary() (F=11, units=64, horizon=96).", caption_style))
    param_rows = [
        ["Model", "Recurrent Formula", "Recurrent", "Dense (64x96+96)", "Total Params", "Keras Match"],
        ["SimpleRNN", "64 x (11 + 64 + 1)", "4,864", "6,240", "11,104", "Yes (11,104)"],
        ["LSTM", "4 x 64 x (11 + 64 + 1)", "19,456", "6,240", "25,696", "Yes (25,696)"],
        ["GRU (Keras)", "3 x 64 x (11 + 64 + 2)", "14,784", "6,240", "21,024", "Yes (21,024)"],
    ]
    story.append(_styled_table(param_rows, [page_w * 0.14, page_w * 0.25, page_w * 0.14, page_w * 0.17, page_w * 0.14, page_w * 0.16]))

    story.extend([
        Paragraph("4.4 Optimizer Evidence, Gradient Clipping, and Manual GradientTape Check", h2_style),
        Paragraph(
            f"Comparing initial architectures and optimizers on the validation split (Table 6) shows all three "
            f"Adam-trained models beat Ridge Regression (12.5801 kWh), with LSTM achieving the lowest validation "
            f"MAE (10.3814 kWh for the saved model). Historical P3-001 to P3-003 are retained; P3-006 to P3-008 match the delivered Adam artifacts. On LSTM, Adam outperformed SGD+Momentum (15.0800 kWh) and plain "
            f"SGD (21.1027 kWh) under the 50-epoch budget. To verify gradient flow directly, "
            f"<code>src/gradient_tape_demo.py</code> executes one manual <code>tf.GradientTape</code> step on a "
            f"64-sample batch: scaled MSE loss decreased from <b>{tape['loss_before']:.6f}</b> to "
            f"<b>{tape['loss_after']:.6f}</b> ({tape['loss_reduction_percent']:.3f}% reduction) with finite "
            f"global gradient norm {tape['global_gradient_norm_before']:.6f}. Separately, "
            f"<code>tests/test_gradient_clipping.py</code> verified per-tensor clipping at threshold 1.0: a "
            f"small vector [0.3, 0.4] (norm {clip['small_gradient']['norm_before']:.1f}) remained unclipped, "
            f"while a large vector [3.0, 4.0] (norm {clip['large_gradient']['norm_before']:.1f}) was scaled to "
            f"[0.6, 0.8] (norm {clip['large_gradient']['norm_after']:.1f}).",
            body_style,
        ),
        Paragraph("Table 6: Phase 3 validation of the five saved model artifacts (seed 42, 64 units).", caption_style),
    ])
    p3_rows = [["Run ID", "Model", "Optimizer", "Best Epoch", "Val MAE (kWh)", "Val RMSE (kWh)", "Val R2"]]
    for r in phase3_rows:
        if r.get("artifact_status") != "matches_saved_artifact":
            continue
        p3_rows.append([
            r["experiment_id"],
            r["model"].upper(),
            r["optimizer"],
            r["best_epoch"],
            f"{float(r['val_mae_kwh']):.4f}",
            f"{float(r['val_rmse_kwh']):.4f}",
            f"{float(r['val_r2']):.4f}",
        ])
    story.append(_styled_table(p3_rows, [page_w * 0.10, page_w * 0.14, page_w * 0.18, page_w * 0.12, page_w * 0.16, page_w * 0.16, page_w * 0.14]))

    # 5. Experiments
    story.extend([
        Paragraph("5. Experiments: Controlled Tuning and Ablation Studies", h1_style),
        Paragraph(
            "Starting from the fixed LSTM reference (64 units, dropout 0.2, tanh, lr 0.001, batch size 64, "
            "Adam, clipnorm 1.0, shuffle False, calendar features True), Phase 4 varies one factor at a time "
            "(Table 7) and conducts six controlled ablation studies (Table 8) on the validation set only.",
            body_style,
        ),
        Paragraph("Table 7: One-factor-at-a-time hyperparameter tuning results (validation set).", caption_style),
    ])
    tune_ids = [
        "reference",
        "tune_learning_rate_0.0003", "tune_learning_rate_0.003",
        "tune_batch_size_32", "tune_batch_size_128",
        "tune_optimizer_sgd", "tune_optimizer_sgd_momentum",
        "tune_units_32", "tune_units_128",
    ]
    t5_rows = [["Run ID", "Changed Factor", "Params", "Best Ep.", "Train MAE", "Val MAE", "Val R2"]]
    for rid in tune_ids:
        r = p4_by_id[rid]
        factor = "Baseline reference" if rid == "reference" else rid.replace("tune_", "")
        t5_rows.append([
            rid, factor, r["parameters"], r["best_epoch"],
            f"{float(r['train_mae_kwh']):.3f}", f"{float(r['val_mae_kwh']):.3f}", f"{float(r['val_r2']):.4f}",
        ])
    story.append(_styled_table(t5_rows, [page_w * 0.28, page_w * 0.22, page_w * 0.09, page_w * 0.09, page_w * 0.11, page_w * 0.11, page_w * 0.10]))

    story.append(Paragraph("Table 8: Controlled ablation studies against the LSTM reference (validation set).", caption_style))
    abl_ids = [
        ("reference", "Reference (dropout=0.2, tanh, LSTM-64, cal=True, shuffle=False)"),
        ("abl_dropout_0.0", "Without Dropout (dropout=0.0)"),
        ("abl_activation_relu", "ReLU activation (vs tanh)"),
        ("abl_activation_sigmoid", "Sigmoid activation (vs tanh)"),
        ("abl_lstm_vs_gru_recurrent_params_gru_74", "Parameter-matched GRU-74 (19,314 vs 19,456 rec. params)"),
        ("abl_calendar_features_False", "Without calendar features (6 numeric channels only)"),
        ("abl_shuffle_True", "Shuffled training windows (shuffle=True after split)"),
        ("abl_augmentation_noise_0.02", "Gaussian training noise, std=0.02"),
        ("abl_augmentation_noise_0.05", "Gaussian training noise, std=0.05"),
    ]
    t6_rows = [["Run ID", "Ablation Question", "Params", "Best Ep.", "Train MAE", "Val MAE", "Val R2"]]
    for rid, desc in abl_ids:
        r = p4_by_id[rid]
        t6_rows.append([
            rid, desc, r["parameters"], r["best_epoch"],
            f"{float(r['train_mae_kwh']):.3f}", f"{float(r['val_mae_kwh']):.3f}", f"{float(r['val_r2']):.4f}",
        ])
    story.append(_styled_table(t6_rows, [page_w * 0.24, page_w * 0.29, page_w * 0.09, page_w * 0.09, page_w * 0.10, page_w * 0.09, page_w * 0.10]))

    sel = p4_by_id["selected_validation"]
    final_seeds = [p4_by_id[f"final_seed{s}"] for s in (42, 43, 44)]
    val_maes = np.array([float(r["val_mae_kwh"]) for r in final_seeds])
    story.append(Paragraph(
        f"<b>Selection and tuning findings:</b> Increasing hidden units to 128 improved validation MAE from "
        f"10.312 to 9.289 kWh, and lr=0.003 improved validation MAE to 10.189 kWh. Combining both yielded "
        f"<code>selected_validation</code> at {float(sel['val_mae_kwh']):.3f} kWh validation MAE (best epoch "
        f"{sel['best_epoch']}). The 128-unit run at lr=0.001 had lower validation MAE (9.289); the original combined configuration was frozen before test evaluation and retained for reproducibility, not described as the global best. No test-based reselection was performed. Gaussian noise 0.02 and 0.05 yielded validation MAE 10.490 and 10.352, respectively, versus 10.312 for the reference. Across the three final seeds (42, 43, 44), validation MAE was "
        f"<b>{val_maes.mean():.4f} &plusmn; {val_maes.std(ddof=1):.4f} kWh</b>. In the ablations, removing "
        f"calendar features degraded validation MAE to 10.962 kWh, shuffling training windows degraded it to "
        f"11.682 kWh, and sigmoid activation slowed convergence (11.968 kWh). The initial ReLU ablation "
        f"exhibited a severe epoch-1 gradient explosion (~5.6e18 MSE); a stabilized rerun with He "
        f"initialization and orthogonal recurrent initialization eliminated the 1e18 blow-up (epoch-1 loss 205.94) "
        f"but still underperformed tanh (11.404 vs 10.312 kWh MAE) and is reported honestly as unstable evidence.",
        body_style,
    ))

    # 6. Results and Error Analysis
    story.extend([
        Paragraph("6. Held-Out Test Results and Error Analysis", h1_style),
        Paragraph(
            "After freezing the model configuration on validation, all baselines and the three final LSTM seeds "
            "were evaluated on the 53 held-out target blocks (Table 9). All neural seeds beat every baseline, "
            "and averaging predictions across the three seeds (Final LSTM ensemble) achieves 11.2207 kWh test MAE "
            "and 18.1097 kWh test RMSE.",
            body_style,
        ),
        Paragraph("Table 9: Held-out test evaluation (53 non-overlapping target blocks, original kWh).", caption_style),
    ])
    t7_rows = [["Model", "Test MAE (kWh)", "Test RMSE (kWh)", "Test R2"]]
    for row in test["baselines_and_final"]:
        t7_rows.append([row["model"], f"{row['MAE']:.4f}", f"{row['RMSE']:.4f}", f"{row['R2']:.4f}"])
    t7_rows.append([
        "Three-seed mean ± std",
        f"{test_summary['MAE_mean']:.4f} ± {test_summary['MAE_std']:.4f}",
        f"{test_summary['RMSE_mean']:.4f} ± {test_summary['RMSE_std']:.4f}",
        f"{test_summary['R2_mean']:.4f} ± {test_summary['R2_std']:.4f}",
    ])
    story.append(_styled_table(t7_rows, [page_w * 0.40, page_w * 0.20, page_w * 0.20, page_w * 0.20]))

    # Learning curve figures + Predicted vs Actual
    story.append(Paragraph("6.1 Learning-Curve Interpretation and Diagnostic Plots", h2_style))
    story.append(Paragraph(
        "Figures 1-4 compare training dynamics across Phase 3 SimpleRNN/GRU and Phase 4 LSTM tuning runs. "
        "In Adam runs, validation loss starts below training loss because Dropout(0.2) is active only during "
        "training, and early stopping halts training before overfitting deepens. In contrast, SGD+Momentum "
        "(Figure 6) decays slowly across all 50 epochs. Figure 7 shows the stabilized ReLU rerun, where the "
        "epoch-1 spike (205.94 MSE) confirms recurrent instability relative to tanh. Figures 8-9 show that "
        "removing calendar features slows convergence and shuffling training windows induces early overfitting "
        "(best epoch 5, validation MAE 11.682 kWh). Figure 10 plots held-out predicted vs actual kWh for the "
        "final ensemble, revealing compression toward ~65-70 kWh during extreme production peaks (>110 kWh) "
        "and occasional overprediction during idle (~4 kWh) periods.",
        body_style,
    ))

    curve_specs = [
        ("outputs/neural/simplernn_adam_learning_curve.png", "Figure 1: Phase 3 SimpleRNN (Adam, 64 units)."),
        ("outputs/neural/gru_adam_learning_curve.png", "Figure 2: Phase 3 GRU (Adam, 64 units)."),
        ("experiments/phase4/reference_curve.png", "Figure 3: Reference LSTM (64 units, lr=0.001)."),
        ("experiments/phase4/tune_units_128_curve.png", "Figure 4: 128-unit tuning run."),
        ("experiments/phase4/final_seed42_curve.png", "Figure 5: Final configuration (seed 42)."),
        ("experiments/phase4/tune_optimizer_sgd_momentum_curve.png", "Figure 6: SGD+Momentum slow convergence."),
        ("experiments/phase4/abl_activation_relu_fixed_curve.png", "Figure 7: Stabilized ReLU rerun (epoch-1 spike)."),
        ("experiments/phase4/abl_calendar_features_False_curve.png", "Figure 8: Without calendar features ablation."),
    ]
    pairs = []
    for i in range(0, len(curve_specs), 2):
        row_cells = []
        for rel, cap in curve_specs[i:i + 2]:
            p = ROOT / rel
            if p.exists():
                row_cells.append([Image(str(p), width=page_w * 0.47, height=55 * mm), Paragraph(cap, caption_style)])
        if row_cells:
            pairs.append(row_cells)
    if pairs:
        grid = Table(pairs, colWidths=[page_w * 0.5, page_w * 0.5])
        grid.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(grid)

    shuf_plot = ROOT / "experiments" / "phase4" / "abl_shuffle_True_curve.png"
    pred_plot = ROOT / "experiments" / "test_predicted_vs_actual.png"
    if shuf_plot.exists() and pred_plot.exists():
        grid2 = Table(
            [[
                [Image(str(shuf_plot), width=page_w * 0.47, height=58 * mm), Paragraph("Figure 9: Shuffled training windows ablation.", caption_style)],
                [Image(str(pred_plot), width=page_w * 0.44, height=70 * mm), Paragraph("Figure 10: Held-out test predicted vs actual (ensemble).", caption_style)],
            ]],
            colWidths=[page_w * 0.5, page_w * 0.5],
        )
        grid2.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        story.append(grid2)

    # Error analysis of worst 20 windows
    cat_counts = Counter(r["failure_category"] for r in worst20)
    story.extend([
        Paragraph("6.2 Error Analysis of the 20 Worst Test Windows", h2_style),
        Paragraph(
            f"Inspecting the 20 highest-MAE test windows in <code>experiments/test_worst_20.csv</code> reveals "
            f"three failure regimes: <b>Peak underprediction</b> ({cat_counts.get('Peak underprediction', 0)}/20 "
            f"windows, where actual spikes reach 110-157 kWh while predictions saturate near 61-70 kWh), "
            f"<b>Peak overprediction</b> ({cat_counts.get('Peak overprediction', 0)}/20 windows, where the plant "
            f"remained idle near 3.6 kWh mean / 5-6 kWh peak—e.g. holidays or shutdowns—but the model predicted "
            f"a typical workday ramp), and <b>Rapid load transition</b> "
            f"({cat_counts.get('Rapid load transition', 0)}/20 windows, abrupt step changes). Table 10 lists "
            f"representative worst windows across all three categories.",
            body_style,
        ),
    ])
    sample_worst = worst20[:5] + [r for r in worst20[5:] if r["failure_category"] != "Peak underprediction"][:3]
    w_rows = [["Rank", "Win ID", "Failure Category", "MAE (kWh)", "Actual Mean", "Pred Mean", "Actual Peak", "Pred Peak"]]
    for r in sample_worst:
        w_rows.append([
            r["rank"], r["window_index"], r["failure_category"],
            f"{float(r['MAE_kWh']):.2f}", f"{float(r['actual_mean_kWh']):.2f}",
            f"{float(r['predicted_mean_kWh']):.2f}", f"{float(r['actual_peak_kWh']):.2f}",
            f"{float(r['predicted_peak_kWh']):.2f}",
        ])
    story.append(KeepTogether([
        Paragraph("Table 10: Representative worst-predicted test windows across failure categories (from test_worst_20.csv).", caption_style),
        _styled_table(w_rows, [
            page_w * 0.08, page_w * 0.08, page_w * 0.23, page_w * 0.11,
            page_w * 0.12, page_w * 0.12, page_w * 0.13, page_w * 0.13,
        ]),
    ]))
    story.append(Paragraph(
        f"<b>Most common confusion &amp; proposed concrete fix:</b> The dominant failure is peak underprediction "
        f"caused by MSE regression averaging over rare extreme surges when only 24 h of local context is visible "
        f"and holiday/shutdown calendars are absent. Concrete fix: {test['proposed_error_fix']}",
        body_style,
    ))

    # 7. Deployment
    size_mb = deploy["models"][0]["size_bytes"] / (1024 * 1024)
    post = test["deployment_postprocessing"]
    story.extend([
        Paragraph("7. Deployment: Inference Pipeline and Live Demo", h1_style),
        Paragraph(
            f"The production inference module <code>src/predict.py</code> accepts raw 96-row observations (or a "
            f"raw CSV path via <code>predict_csv</code>), applies the identical midnight-timestamp check, cyclic "
            f"calendar engineering, and saved training-fitted <code>StandardScaler</code> parameters "
            f"(<code>outputs/scaler_parameters.npz</code>), and generates a 96-step kWh forecast alongside peak "
            f"load, peak step, and elapsed latency. A Streamlit application (<code>app/app.py</code>) wraps this "
            f"pipeline to display load curves, peak metrics, and test failure examples. The live demo uses the same three-seed ensemble; the forecast is floored at zero after inverse scaling. The frozen test predictions had {post['negative_steps_clipped']} negative values out of {post['total_steps']}; after applying the serving rule, MAE is {post['MAE']:.4f}, RMSE {post['RMSE']:.4f}, and R2 {post['R2']:.4f}. Historical unclipped metrics are retained. "
            f"A historical {deploy['hardware']} across {deploy['runs']} timed runs recorded mean latency "
            f"<b>{deploy['mean_inference_ms']:.2f} ms</b> (median {deploy['median_inference_ms']:.2f} ms, "
            f"std {deploy['std_inference_ms']:.2f} ms, warmup {deploy['warmup_inference_ms']:.2f} ms), and each "
            f"saved Keras model (<code>models/final_seed42..44.keras</code>) occupies <b>{size_mb:.2f} MB</b> "
            f"({deploy['models'][0]['size_bytes']:,} bytes) on disk (Table 11). The historical benchmark did not record its model count, so the new ensemble latency is not verified by it.",
            body_style,
        ),
    ])
    dep_rows = [
        ["Component / Metric", "Command or Measured Value", "Purpose"],
        ["CLI Inference", "python -m src.predict --csv <path> --json", "Raw 96-row preprocessing + forecast JSON"],
        ["Live Web Demo", "streamlit run app/app.py", "Interactive upload, peak card & failure example"],
        ["Historical Mean / Median Latency", f"{deploy['mean_inference_ms']:.2f} ms / {deploy['median_inference_ms']:.2f} ms", "Historical CPU run; new ensemble latency not benchmarked"],
        ["Model Artifact Size", f"{size_mb:.2f} MB ({deploy['models'][0]['size_bytes']:,} bytes) per seed", "Saved in models/final_seed42..44.keras"],
    ]
    story.append(KeepTogether([
        Paragraph("Table 11: Inference pipeline entry points and measured deployment metrics.", caption_style),
        _styled_table(dep_rows, [page_w * 0.24, page_w * 0.40, page_w * 0.36], right_align_from=None),
    ]))

    # 8. Limitations, Ethical Considerations, AI Tools & Future Work
    story.extend([
        Paragraph("8. Limitations, Ethical Considerations, AI Disclosure, and Future Work", h1_style),
        Paragraph(
            "<b>Limitations &amp; ethics:</b> (1) Data come from a single steel plant over one calendar year "
            "(2018), so seasonal distribution shift between training and late-year test periods and transferability "
            "to other facilities remain unverified. (2) The dataset is public and contains no personal identifiers. "
            "(3) Reported financial and carbon benefits are potential decision-support estimates, not measured "
            "savings or certified EU CBAM emissions audits. (4) Future work includes adding 168-hour (weekly) "
            "input context, holiday indicators, prediction intervals, and peak-transition oversampling.",
            body_style,
        ),
        Paragraph(
            "<b>AI coding assistants disclosure:</b> In accordance with course policy, AI coding assistance was "
            "used as an engineering aid for repository auditing, test scaffolding, code refactoring, and document "
            "formatting. Historical training artifacts were supplied by the team. This corrected release uses an independent saved-weight audit; a complete live TensorFlow/Streamlit run remains to be performed in the team environment.",
            body_style,
        ),
    ])

    # 9. Team Contributions Table
    story.extend([
        Paragraph("9. Team Contributions", h1_style),
        Paragraph("Table 12: Member ownership, repository files, and neural experiments run.", caption_style),
    ])
    team_rows = [
        ["Member (GitHub)", "Work Package", "Main Files Owned", "Experiments Run"],
        ["Wafaa\n(wafaaalkaddaf-afk)", "Tech Lead, EDA, Baselines", "README.md, configs/, 01_eda.ipynb, src/data.py, src/models.py (baselines)", "Baselines B001-B003 & reproduced baselines"],
        ["Mariam\n(Maryam7075m)", "Data Engineer", "src/data.py, 02_preprocessing.ipynb, run_preprocessing.py", "Leakage audit, calendar and Gaussian-noise ablations"],
        ["Donia Ali\n(dodoali202005-netizen)", "Model Architect", "src/models.py (RNN/LSTM/GRU), src/gradient_tape_demo.py, docs/phase3_neural_models.md", "Phase 3 P3-001..005; saved artifact audit P3-006..008; GradientTape & clipping"],
        ["Menna Allah Ahmed\n(mn26-s)", "Experimentation Engineer", "src/run_experiments.py, src/train_neural.py, configs/phase4.yaml", "17 reference/tuning/ablation runs + selection + 3 final seeds"],
        ["Rodina Hassan\n(RodinaHassan)", "Evaluation & Deployment", "src/evaluate.py, src/predict.py, app/app.py, report/", "Held-out test evaluation, 20-window error & latency"],
    ]
    story.append(_styled_table(team_rows, [page_w * 0.22, page_w * 0.18, page_w * 0.34, page_w * 0.26], right_align_from=None))

    # 10. References
    story.extend([
        Paragraph("10. References", h1_style),
        Paragraph(
            "1. V E, S., Shin, C., &amp; Cho, Y. (2021). <i>Steel Industry Energy Consumption</i> [Dataset]. "
            "UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C (CC BY 4.0).<br/>"
            "2. Sathishkumar, V. E., Shin, C., &amp; Cho, Y. (2021). Efficient energy consumption prediction "
            "model for a data analytic-enabled industry building in a smart city. <i>Building Research &amp; "
            "Information</i>, 49(1), 127-143.<br/>"
            "3. European Commission. Carbon Border Adjustment Mechanism (CBAM). "
            "https://taxation-customs.ec.europa.eu/carbon-border-adjustment-mechanism_en",
            body_style,
        ),
    ])

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
    )
    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return pdf_path


def generate_ppt():
    ppt_path = ROOT / "report" / "slides.pptx"
    test = json.loads((ROOT / "experiments" / "test_results.json").read_text(encoding="utf-8"))
    deploy = json.loads((ROOT / "experiments" / "deployment_metrics.json").read_text(encoding="utf-8"))
    ts = test["test_summary"]
    ens = next(r for r in test["baselines_and_final"] if "ensemble" in r["model"].lower())
    sn = next(r for r in test["baselines_and_final"] if "Seasonal" in r["model"])
    lv = next(r for r in test["baselines_and_final"] if "Last" in r["model"])
    rg = next(r for r in test["baselines_and_final"] if "Ridge" in r["model"])

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slides = [
        ("GreenTrade AI", ["24-Hour Steel-Plant Electricity Forecasting", "AIE231 Neural Networks | Alamein International University"]),
        ("The Problem & Metric", ["Plant planners need a 24-hour ahead load forecast", "Underforecasting: surprise demand charges; Overforecasting: wasted planning", "Primary metric: MAE in kWh; Secondary: RMSE, R2"]),
        ("Data & Leak-Free Pipeline", ["35,040 readings at 15-min resolution (UCI ID 851)", "Fixed NSM=0 midnight timestamp quirk (+1 day shift)", "96-step input (11 features) -> 96-step Usage_kWh forecast", "Chronological 70/15/15 split; train-only StandardScaler"]),
        ("Baselines (Held-Out Test)", [f"Seasonal naive (tomorrow = today): {sn['MAE']:.4f} kWh MAE", f"Last value: {lv['MAE']:.4f} kWh MAE", f"Ridge regression: {rg['MAE']:.4f} kWh MAE (strongest baseline)"]),
        ("Neural Models & Depth", ["SimpleRNN (11,104), LSTM (25,696), GRU (21,024) — verified by hand", "Regularization: Dropout(0.2), EarlyStopping(patience=10), clipnorm=1.0", "Manual tf.GradientTape step verified loss decrease (1.923 -> 1.894)"]),
        ("Controlled Tuning & Ablations", ["One-factor tuning: learning rate, batch size, optimizer, hidden units", "6 ablations: dropout, activation, GRU-74, calendar, shuffle, Gaussian noise (MAE 10.490 / 10.352 kWh vs reference 10.312)", "Frozen LSTM: 128 units, lr=0.003, Adam (combined validation MAE 9.898; best single trial 9.289)"]),
        ("Final Results (Held-Out Test)", ["3-seed validation MAE: 10.1529 ± 0.3098 kWh", f"3-seed test MAE: {ts['MAE_mean']:.4f} ± {ts['MAE_std']:.4f} kWh", f"Ensemble test MAE: {ens['MAE']:.4f} kWh | RMSE: {ens['RMSE']:.4f} | R2: {ens['R2']:.4f}", "21.15% MAE improvement over Ridge; 24.21% over Seasonal Naive"]),
        ("Error Analysis (Worst 20 Windows)", ["Peak underprediction (14/20): actual spikes 110-157 kWh vs ~65 kWh pred", "Peak overprediction (3/20): idle/holiday ~4 kWh days predicted as workdays", "Rapid transitions (3/20): abrupt step changes", "Proposed fix: 168-hour weekly context + peak-transition oversampling"]),
        ("Inference Pipeline & Live Demo", ["src/predict.py: raw 96 rows -> identical preprocessing -> 96-step forecast", "Average three saved seed models, floor negative kWh at zero", "Clipped test MAE: 11.2200 kWh. App shows live prediction time and peak"]),
        ("Limitations & Team Ownership", ["Single plant & year (2018); decision-support only, not certified CBAM audit", "Wafaa (Tech Lead/EDA/Baselines), Mariam (Data), Donia (Architect)", "Menna (Experiments), Rodina (Evaluation & Deployment)"]),
    ]
    for title, bullets in slides:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        body = slide.placeholders[1].text_frame
        body.clear()
        for i, bullet in enumerate(bullets):
            paragraph = body.paragraphs[0] if i == 0 else body.add_paragraph()
            paragraph.text = bullet
            paragraph.level = 0
            paragraph.font.size = Pt(22)
    prs.save(ppt_path)
    return ppt_path


if __name__ == "__main__":
    print(generate_pdf())
    print(generate_ppt())
