
from pathlib import Path
from datetime import datetime
import warnings

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether,
)
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[3]

GENERATED_DIR = ROOT / "reports" / "generated"
FIGURES_DIR = ROOT / "reports" / "figures"
OUTPUT_DIR = GENERATED_DIR / "business_reports"

PDF_PATH = OUTPUT_DIR / "MarketMind_AI_Executive_Report.pdf"
EXCEL_PATH = OUTPUT_DIR / "MarketMind_AI_Analytics_Workbook.xlsx"
MANIFEST_PATH = OUTPUT_DIR / "reporting_manifest.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------
# SOURCE FILES
# ---------------------------------------------------------

SOURCE_FILES = {
    "Forecast Overall": "fixed_origin_model_comparison.csv",
    "Forecast Segments": "fixed_origin_segment_comparison.csv",
    "Customer Segments": "customer_intelligence/customer_segment_profiles.csv",
    "Customer Behaviour": "customer_intelligence/customer_purchase_behavior_summary.csv",
    "Recommendation Models": "recommendations/final_recommendation_model_comparison.csv",
    "Inventory Departments": "inventory/inventory_department_summary.csv",
    "Inventory Validation": "inventory/inventory_validation_results.csv",
    "Anomaly Departments": "anomaly_detection/anomalies_by_department.csv",
    "Anomaly Validation": "anomaly_detection/anomaly_validation_results.csv",
    "SHAP Importance": "explainability/xgboost_shap_feature_importance.csv",
    "SHAP Samples": "explainability/xgboost_shap_sample_explanations.csv",
    "SHAP Local": "explainability/xgboost_shap_top_local_explanations.csv",
}


CHART_FILES = [
    ("Forecasting Model Comparison",
     "fixed_origin_overall_comparison.png"),
    ("Forecasting Category Comparison",
     "fixed_origin_category_comparison.png"),
    ("Customer Segment Distribution",
     "customer_intelligence/customer_segment_distribution.png"),
    ("Customer Basket Size",
     "customer_intelligence/customer_basket_size_distribution.png"),
    ("Market Basket Lift",
     "customer_intelligence/market_basket_top_lift.png"),
    ("Inventory Stockout Risk",
     "inventory/inventory_stockout_risk.png"),
    ("Inventory Reorder by Department",
     "inventory/inventory_reorder_by_department.png"),
    ("Demand Anomalies by Department",
     "anomaly_detection/anomalies_by_department.png"),
    ("SHAP Global Feature Importance",
     "explainability/xgboost_shap_global_importance.png"),
    ("SHAP Contribution Distribution",
     "explainability/xgboost_shap_distribution.png"),
]


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

def load_csv(path):
    if not path.exists():
        return None

    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as exc:
        print(f"WARNING: Could not read {path.name}: {exc}")
        return None


def load_source(name):
    relative_path = SOURCE_FILES[name]
    return load_csv(GENERATED_DIR / relative_path)


def format_number(value, decimals=2):
    try:
        return f"{float(value):,.{decimals}f}"
    except (ValueError, TypeError):
        return str(value)


def find_row(df, column, value):
    if df is None or column not in df.columns:
        return None

    matches = df[df[column].astype(str).str.upper() == str(value).upper()]

    if matches.empty:
        return None

    return matches.iloc[0]


def safe_text(value):
    if pd.isna(value):
        return "Not available"
    return str(value)


# ---------------------------------------------------------
# LOAD ANALYTICS
# ---------------------------------------------------------

def load_analytics():
    data = {}

    for name in SOURCE_FILES:
        data[name] = load_source(name)

    return data


# ---------------------------------------------------------
# EXCEL WORKBOOK
# ---------------------------------------------------------

def create_excel_workbook():
    print("\n1. Creating Excel analytics workbook...")

    manifest = []

    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:

        # Executive overview
        overview = pd.DataFrame([
            ["Project", "MarketMind AI"],
            ["Description",
             "AI-powered retail analytics and inventory optimization"],
            ["Forecasting Dataset", "Walmart M5"],
            ["Customer Dataset", "Instacart"],
            ["Inventory Inputs",
             "Synthetic stock and supplier operational fields"],
            ["Report Generated",
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ["Data Note",
             "M5 and Instacart are separate datasets."],
            ["Financial Data Note",
             "No actual Instacart product prices or revenue are available."],
        ], columns=["Field", "Value"])

        overview.to_excel(
            writer, sheet_name="Executive Overview", index=False
        )

        # Include all generated CSV files.
        csv_files = sorted(GENERATED_DIR.rglob("*.csv"))

        used_sheet_names = {"Executive Overview"}

        for path in csv_files:

            if OUTPUT_DIR in path.parents:
                continue

            relative = path.relative_to(GENERATED_DIR)

            try:
                df = pd.read_csv(path, low_memory=False)

                if len(df) > 1_048_575:
                    print(f"WARNING: Skipping Excel row-limit file: {relative}")
                    manifest.append({
                        "file": str(relative),
                        "status": "Skipped - Excel row limit",
                        "rows": len(df),
                        "columns": len(df.columns),
                    })
                    continue

                base_name = path.stem.replace("_", " ").title()
                sheet_name = base_name[:31]
                counter = 1

                while sheet_name in used_sheet_names:
                    suffix = f"_{counter}"
                    sheet_name = base_name[:31 - len(suffix)] + suffix
                    counter += 1

                used_sheet_names.add(sheet_name)

                df.to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False
                )

                manifest.append({
                    "file": str(relative),
                    "status": "Included",
                    "rows": len(df),
                    "columns": len(df.columns),
                })

                print(f"Added worksheet: {sheet_name} ({len(df)} rows)")

            except Exception as exc:
                print(f"WARNING: Skipped {relative}: {exc}")

                manifest.append({
                    "file": str(relative),
                    "status": f"Failed: {exc}",
                    "rows": 0,
                    "columns": 0,
                })

    # Format workbook
    workbook = load_workbook(EXCEL_PATH)

    header_fill = PatternFill(
        "solid",
        fgColor="17365D"
    )

    header_font = Font(
        bold=True,
        color="FFFFFF",
        size=10
    )

    for worksheet in workbook.worksheets:

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

        worksheet.row_dimensions[1].height = 25

        for column_cells in worksheet.columns:

            column_letter = get_column_letter(
                column_cells[0].column
            )

            max_length = 0

            for cell in column_cells[:200]:
                value = str(cell.value) if cell.value is not None else ""
                max_length = max(max_length, len(value))

            worksheet.column_dimensions[column_letter].width = min(
                max(max_length + 2, 12),
                38
            )

    workbook.save(EXCEL_PATH)

    pd.DataFrame(manifest).to_csv(
        MANIFEST_PATH,
        index=False
    )

    print(f"Excel workbook saved: {EXCEL_PATH}")
    print(f"Manifest saved: {MANIFEST_PATH}")
    print(f"Worksheets created: {len(used_sheet_names)}")
    print(f"CSV files processed: {len(manifest)}")


# ---------------------------------------------------------
# PDF HELPERS
# ---------------------------------------------------------

def add_section(story, title, styles):
    story.append(Spacer(1, 8))
    story.append(Paragraph(title, styles["Section"]))
    story.append(Spacer(1, 5))


def add_table(story, dataframe, columns=None, max_rows=10):
    if dataframe is None or dataframe.empty:
        story.append(Paragraph("Data not available.", getSampleStyleSheet()["BodyText"]))
        return

    df = dataframe.copy()

    if columns:
        available = [c for c in columns if c in df.columns]
        df = df[available]

    df = df.head(max_rows)

    table_data = [
        [str(column).replace("_", " ").title() for column in df.columns]
    ]

    for _, row in df.iterrows():
        table_data.append([
            safe_text(value) for value in row.tolist()
        ])

    table = Table(
        table_data,
        repeatRows=1,
        hAlign="LEFT"
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("LEADING", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9E2F3")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F2F6FA")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

    story.append(table)
    story.append(Spacer(1, 8))


def add_chart(story, title, relative_path, styles):
    path = FIGURES_DIR / relative_path

    if not path.exists():
        print(f"WARNING: Chart not found: {path}")
        return

    story.append(Paragraph(title, styles["Subsection"]))

    chart = Image(str(path))
    chart._restrictSize(165 * mm, 95 * mm)

    story.append(chart)
    story.append(Spacer(1, 8))


def add_footer(canvas, document):
    canvas.saveState()

    canvas.setStrokeColor(colors.HexColor("#D9E2F3"))
    canvas.line(18 * mm, 15 * mm, 192 * mm, 15 * mm)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))

    canvas.drawString(
        18 * mm,
        10 * mm,
        "MarketMind AI | Retail Analytics"
    )

    canvas.drawRightString(
        192 * mm,
        10 * mm,
        f"Page {document.page}"
    )

    canvas.restoreState()


# ---------------------------------------------------------
# EXECUTIVE PDF
# ---------------------------------------------------------

def create_pdf_report(data):
    print("\n2. Creating executive PDF report...")

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="CoverTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=31,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=15,
    ))

    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading2"],
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=8,
        spaceAfter=7,
    ))

    styles.add(ParagraphStyle(
        name="Subsection",
        parent=styles["Heading3"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#365F91"),
        spaceBefore=8,
        spaceAfter=5,
    ))

    styles.add(ParagraphStyle(
        name="SmallNote",
        parent=styles["BodyText"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#555555"),
    ))

    story = []

    # Cover page
    story.append(Spacer(1, 40 * mm))
    story.append(Paragraph("MARKETMIND AI", styles["CoverTitle"]))

    story.append(Paragraph(
        "Executive Retail Analytics Report",
        styles["Heading1"]
    ))

    story.append(Spacer(1, 10 * mm))

    story.append(Paragraph(
        "Demand Forecasting | Customer Intelligence | "
        "Recommendations | Inventory Optimization | "
        "Anomaly Detection | Explainability",
        styles["BodyText"]
    ))

    story.append(Spacer(1, 20 * mm))

    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}",
        styles["BodyText"]
    ))

    story.append(Paragraph(
        "Analytics based on Walmart M5 and Instacart datasets, "
        "with separately identified synthetic inventory inputs.",
        styles["SmallNote"]
    ))

    story.append(PageBreak())

    # Executive summary
    add_section(story, "1. Executive Summary", styles)

    customer = data.get("Customer Behaviour")
    forecast = data.get("Forecast Overall")
    recommendation = data.get("Recommendation Models")
    inventory = data.get("Inventory Departments")
    anomalies = data.get("Anomaly Departments")
    shap = data.get("SHAP Importance")

    summary_lines = []

    if customer is not None and not customer.empty:
        row = customer.iloc[0]

        summary_lines.append(
            f"Customer analysis covers "
            f"{format_number(row.get('total_customers', 0), 0)} customers, "
            f"with an average of "
            f"{format_number(row.get('avg_orders_per_customer', 0))} "
            f"orders per customer."
        )

    if forecast is not None and not forecast.empty:
        overall = forecast[
            forecast["segment_type"].astype(str).str.upper() == "OVERALL"
        ]

        if not overall.empty:
            best = overall.sort_values("wape").iloc[0]

            summary_lines.append(
                f"The best overall result in the available fixed-origin "
                f"comparison is {best['model']} at the "
                f"{int(best['horizon_days'])}-day horizon, with WAPE "
                f"{format_number(best['wape'])}%."
            )

    if recommendation is not None and not recommendation.empty:
        best = recommendation.sort_values(
            "precision_at_5",
            ascending=False
        ).iloc[0]

        summary_lines.append(
            f"The highest Precision@5 in the current recommendation "
            f"comparison is {best['method']} at "
            f"{format_number(best['precision_at_5'], 6)}."
        )

    if inventory is not None and not inventory.empty:
        total_reorders = inventory["reorder_records"].sum()

        summary_lines.append(
            f"Inventory planning identifies "
            f"{format_number(total_reorders, 0)} product-store records "
            f"requiring replenishment."
        )

    if anomalies is not None and not anomalies.empty:
        total_anomalies = anomalies["total_anomalies"].sum()

        summary_lines.append(
            f"The demand anomaly analysis identifies "
            f"{format_number(total_anomalies, 0)} anomalies "
            f"in the analyzed window."
        )

    for line in summary_lines:
        story.append(Paragraph(f"• {line}", styles["BodyText"]))
        story.append(Spacer(1, 5))

    # Forecasting
    add_section(story, "2. Demand Forecasting", styles)

    if forecast is not None:
        overall = forecast[
            forecast["segment_type"].astype(str).str.upper() == "OVERALL"
        ].copy()

        add_table(
            story,
            overall,
            [
                "model",
                "horizon_days",
                "mae",
                "rmse",
                "wape",
                "actual_sales",
                "forecast_sales",
            ],
            15
        )

    add_chart(
        story,
        "Fixed-Origin Model Comparison",
        "fixed_origin_overall_comparison.png",
        styles
    )

    add_chart(
        story,
        "Category-Level Forecast Comparison",
        "fixed_origin_category_comparison.png",
        styles
    )

    story.append(PageBreak())

    # Customer intelligence
    add_section(story, "3. Customer Intelligence", styles)

    add_table(
        story,
        customer,
        [
            "total_customers",
            "avg_orders_per_customer",
            "avg_basket_size",
            "avg_reorder_ratio",
        ],
        5
    )

    add_table(
        story,
        data.get("Customer Segments"),
        [
            "segment_id",
            "customer_count",
            "total_orders",
            "avg_days_between_orders",
            "avg_basket_size",
            "avg_reorder_ratio",
        ],
        10
    )

    add_chart(
        story,
        "Customer Segment Distribution",
        "customer_intelligence/customer_segment_distribution.png",
        styles
    )

    add_chart(
        story,
        "Customer Basket Size Distribution",
        "customer_intelligence/customer_basket_size_distribution.png",
        styles
    )

    story.append(PageBreak())

    # Recommendations
    add_section(story, "4. Product Recommendation Evaluation", styles)

    add_table(
        story,
        recommendation,
        [
            "method",
            "precision_at_5",
            "recall_at_5",
            "recommendation_coverage",
        ],
        15
    )

    story.append(Paragraph(
        "Recommendation results are experimental and based on the "
        "available Instacart evaluation split. They are not evidence "
        "of production performance.",
        styles["SmallNote"]
    ))

    add_chart(
        story,
        "Market Basket Association Analysis",
        "customer_intelligence/market_basket_top_lift.png",
        styles
    )

    # Inventory
    add_section(story, "5. Inventory Optimization", styles)

    add_table(
        story,
        inventory,
        [
            "cat_id",
            "product_store_records",
            "avg_daily_demand",
            "avg_current_stock",
            "avg_safety_stock",
            "avg_reorder_point",
            "reorder_records",
            "total_reorder_units",
        ],
        10
    )

    story.append(Paragraph(
        "Important: Demand is based on historical M5 sales. Current stock "
        "and supplier-related inputs are synthetic planning data.",
        styles["SmallNote"]
    ))

    add_chart(
        story,
        "Inventory Stockout Risk",
        "inventory/inventory_stockout_risk.png",
        styles
    )

    add_chart(
        story,
        "Reorder Quantity by Department",
        "inventory/inventory_reorder_by_department.png",
        styles
    )

    story.append(PageBreak())

    # Anomaly detection
    add_section(story, "6. Demand Anomaly Detection", styles)

    add_table(
        story,
        anomalies,
        [
            "cat_id",
            "DEMAND_SPIKE",
            "DEMAND_DROP",
            "total_anomalies",
        ],
        10
    )

    add_chart(
        story,
        "Demand Anomalies by Department",
        "anomaly_detection/anomalies_by_department.png",
        styles
    )

    # Explainability
    add_section(story, "7. XGBoost Model Explainability", styles)

    add_table(
        story,
        shap,
        [
            "feature",
            "mean_absolute_shap",
            "mean_shap",
            "importance_rank",
        ],
        15
    )

    add_chart(
        story,
        "Global SHAP Feature Importance",
        "explainability/xgboost_shap_global_importance.png",
        styles
    )

    add_chart(
        story,
        "SHAP Contribution Distribution",
        "explainability/xgboost_shap_distribution.png",
        styles
    )

    # Limitations
    story.append(PageBreak())

    add_section(story, "8. Data Scope and Limitations", styles)

    limitations = [
        "Walmart M5 and Instacart are separate datasets and do not represent "
        "one combined retailer.",
        "Instacart does not provide actual product prices or absolute "
        "calendar dates. Revenue and monetary RFM metrics are not calculated.",
        "Inventory stock and supplier attributes are synthetic inputs, "
        "not actual retailer operational records.",
        "Forecasting and recommendation evaluations are experimental and "
        "require additional validation across time periods and stores.",
        "Demand anomaly detection uses a historical rolling baseline and "
        "a three-standard-deviation threshold. Zero-variance histories "
        "and insufficient baselines have classification limitations.",
        "SHAP explains model contributions for the analyzed sample. "
        "It does not establish causality.",
    ]

    for item in limitations:
        story.append(Paragraph(f"• {item}", styles["BodyText"]))
        story.append(Spacer(1, 7))

    story.append(Spacer(1, 10))

    story.append(Paragraph(
        "This report summarizes experimental analytics outputs. "
        "The models and planning logic should undergo further validation "
        "before operational or production use.",
        styles["SmallNote"]
    ))

    document = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=22 * mm,
        title="MarketMind AI Executive Report",
        author="MarketMind AI",
    )

    document.build(
        story,
        onFirstPage=add_footer,
        onLaterPages=add_footer
    )

    print(f"PDF report saved: {PDF_PATH}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("=" * 70)
    print("MARKETMIND AI - AUTOMATED BUSINESS REPORTING")
    print("=" * 70)

    print("\nLoading analytics source files...")
    data = load_analytics()

    for name, df in data.items():
        if df is None:
            print(f"WARNING: {name} source not available.")
        else:
            print(f"Loaded {name}: {len(df)} rows")

    create_excel_workbook()
    create_pdf_report(data)

    print("\n" + "=" * 70)
    print("BUSINESS REPORTING COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")
    print(f"1. {PDF_PATH}")
    print(f"2. {EXCEL_PATH}")
    print(f"3. {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
