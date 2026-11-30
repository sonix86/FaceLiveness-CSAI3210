"""Generate the coursework PDF from the student's details and evaluation run."""

import argparse
from html import escape
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlsplit

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


PROJECT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#1F2B38")
TEAL = colors.HexColor("#166C64")
MUTED = colors.HexColor("#4F5D6B")
LINE = colors.HexColor("#D5DEE4")
WASH = colors.HexColor("#EEF4F4")
PRESENTATIONS = ("real", "print", "screen", "replay")
SPLITS = ("train", "val", "test")
TRAINING_FIELDS = (
    "backbone", "pretrained_weights", "frozen", "trainable", "image_size",
    "batch_size", "head_epochs", "finetune_epochs", "head_lr", "finetune_lr",
    "seed", "weight_decay",
)

STYLES = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=31, leading=34,
                            spaceAfter=10, textColor=INK),
    "section": ParagraphStyle("section", fontName="Helvetica-Bold", fontSize=16, leading=19,
                              spaceBefore=12, spaceAfter=5, textColor=TEAL,
                              keepWithNext=True),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=15,
                           spaceAfter=7, textColor=INK),
    "note": ParagraphStyle("note", fontName="Helvetica", fontSize=10, leading=14,
                           spaceAfter=6, textColor=MUTED),
}


def read_json(path):
    """Read an object, including JSON saved by Windows PowerShell."""
    with path.open(encoding="utf-8-sig") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return result


def text_field(mapping, key):
    value = mapping.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text.")
    return value.strip()


def validate_details(details):
    for key in (
        "name", "student_id", "github_url", "collection_method",
        "collection_conditions", "ai_disclosure",
    ):
        if not text_field(details, key):
            raise ValueError(f"Fill in {key} in the report details.")
    url = urlsplit(details["github_url"].strip())
    if (
        url.scheme != "https"
        or url.hostname != "github.com"
        or len(url.path.strip("/").split("/")) < 2
    ):
        raise ValueError("Enter the HTTPS URL of your GitHub repository.")
    failures = details.get("failures")
    if not isinstance(failures, list) or len(failures) not in (2, 3):
        raise ValueError("Record two or three observed failure cases.")
    for case in failures:
        if not isinstance(case, dict) or not all(
            text_field(case, key) for key in ("observation", "expected", "predicted", "explanation")
        ):
            raise ValueError("Complete all fields for each observed failure.")
        expected = case["expected"].strip()
        predicted = case["predicted"].strip()
        if expected not in ("REAL", "FAKE") or predicted not in ("REAL", "FAKE", "NO FACE"):
            raise ValueError("Use REAL, FAKE or, for the prediction only, NO FACE.")
        if expected == predicted:
            raise ValueError("Each failure must show an incorrect or missing decision.")
    ethics = details.get("ethics")
    if not isinstance(ethics, dict) or not all(
        text_field(ethics, key) for key in ("consent_and_privacy", "risks_and_limitations")
    ):
        raise ValueError("Complete both ethics fields.")


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Evaluation counts must be nonnegative integers.")
    return value


def rate(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Evaluation rates and the threshold must be between 0 and 1.")
    return value


def validate_metrics(metrics, expected_real, expected_fake):
    matrix = metrics["matrix"]
    fake_as_fake = count(matrix["fake_as_fake"])
    fake_as_real = count(matrix["fake_as_real"])
    real_as_fake = count(matrix["real_as_fake"])
    real_as_real = count(matrix["real_as_real"])
    if (
        not expected_real or not expected_fake
        or real_as_real + real_as_fake != expected_real
        or fake_as_fake + fake_as_real != expected_fake
    ):
        raise ValueError("The confusion matrix must match the REAL and FAKE dataset totals.")
    if (
        abs(rate(metrics["fake_accept_rate"]) - fake_as_real / expected_fake) > 0.0001
        or abs(rate(metrics["real_reject_rate"]) - real_as_fake / expected_real) > 0.0001
    ):
        raise ValueError("The error rates must match the confusion matrix.")


def validate_evaluation(result):
    for split in SPLITS:
        data = result["data"][split]
        if not count(data["subjects"]):
            raise ValueError("Each evaluation split needs at least one subject.")
        for key in PRESENTATIONS:
            count(data[key])
    for name in TRAINING_FIELDS:
        if result["training"][name] in (None, ""):
            raise ValueError(f"Evaluation is missing training setting {name}.")

    operating_point = result["operating_point"]
    rate(operating_point["threshold"])
    rate(operating_point["val_max_fake_accept_rate"])
    validation_data = result["data"]["val"]
    test_data = result["data"]["test"]
    validate_metrics(operating_point["validation"], validation_data["real"],
                     sum(validation_data[key] for key in PRESENTATIONS[1:]))
    validate_metrics(result["test"], test_data["real"],
                     sum(test_data[key] for key in PRESENTATIONS[1:]))
    for key in PRESENTATIONS:
        row = result["test"]["by_presentation"][key]
        total = count(row["total"])
        incorrect = count(row["incorrect"])
        if total != test_data[key] or incorrect > total:
            raise ValueError(f"Invalid test counts for {key}.")
    by_type = result["test"]["by_presentation"]
    matrix = result["test"]["matrix"]
    if (
        by_type["real"]["incorrect"] != matrix["real_as_fake"]
        or sum(by_type[key]["incorrect"] for key in PRESENTATIONS[1:]) != matrix["fake_as_real"]
    ):
        raise ValueError("The error counts by presentation must match the confusion matrix.")


def paragraph(value, style="body"):
    return Paragraph(escape(str(value)).replace("\n", "<br/>"), STYLES[style])


def detail(mapping, key, prompt):
    value = text_field(mapping, key)
    return paragraph(value or prompt, "body" if value else "note")


def percent(value):
    return f"{value:.2%}"


def table(rows, widths):
    result = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), WASH),
        ("TEXTCOLOR", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
    ]))
    return result


def first_page(details, evaluation):
    data = evaluation["data"] if evaluation else {}
    training = evaluation["training"] if evaluation else {}
    rows = [["Split", "People", "Real", "Print", "Screen", "Replay", "All images"]]
    for split, title in zip(SPLITS, ("Training", "Validation", "Held-out test")):
        counts = data.get(split)
        row = [title, "-", "-", "-", "-", "-", "-"]
        if counts:
            row = [title, counts["subjects"], *(counts[key] for key in PRESENTATIONS),
                   sum(counts[key] for key in PRESENTATIONS)]
        rows.append(row)

    name = text_field(details, "name") or "[Your name]"
    student_id = text_field(details, "student_id") or "[Student ID]"
    github_url = text_field(details, "github_url")
    identity = [
        paragraph(f"{name}  |  {student_id}", "note"),
        paragraph(github_url or "[GitHub repository URL]", "note"),
    ]
    if github_url.startswith("https://"):
        identity[1] = Paragraph(
            f'<link href="{escape(github_url, quote=True)}" color="#166C64">'
            f'{escape(github_url)}</link>',
            STYLES["note"],
        )

    story = [
        paragraph("Fool the Camera", "title"),
        paragraph("Face liveness detection from a mobile camera"),
        *identity,
        paragraph("Dataset and split", "section"),
        detail(details, "collection_method", "[Describe your collection, labeling and camera setup.]"),
        detail(details, "collection_conditions", "[List the collection conditions and devices you varied.]"),
        paragraph("All presentations of a given person are assigned to one split. "
                  "The print, screen and replay categories share the FAKE training label."),
        table(rows, [96, 54, 52, 52, 58, 58, 75]),
        Spacer(1, 4),
        paragraph("Transfer learning", "section"),
    ]
    if training:
        image_size = training["image_size"]
        if isinstance(image_size, int):
            image_size = f"{image_size} x {image_size}"
        story.extend([
            paragraph(f'{training["backbone"]} initialized with {training["pretrained_weights"]}. '
                      "The final layer outputs one liveness logit."),
            paragraph("Frozen layers and statistics", "note"),
            paragraph(training["frozen"]),
            paragraph("Trainable layers", "note"),
            paragraph(training["trainable"]),
            paragraph(f'Training used inputs of size {image_size} and batches of '
                      f'{training["batch_size"]}. The head trained for {training["head_epochs"]} '
                      f'epochs at a learning rate of {training["head_lr"]}. The fine-tuning '
                      f'schedule specified {training["finetune_epochs"]} epochs at a learning rate '
                      f'of {training["finetune_lr"]}. AdamW used weight decay '
                      f'{training["weight_decay"]}, and the random seed was {training["seed"]}.'),
        ])
    else:
        story.extend([
            paragraph("The pipeline initializes MobileNetV3 Small with ImageNet weights "
                      "and replaces the final layer with one liveness logit."),
            paragraph("The first stage freezes the feature extractor and trains the classifier. "
                      "When fine-tuning is enabled, the last two feature modules and classifier "
                      "train at a smaller learning rate. Feature batch normalization retains "
                      "the stored population statistics."),
            paragraph("[Training settings will be read from the completed run.]", "note"),
        ])
    story.extend([
        paragraph("Freezing early features preserves transferable visual features and reduces the "
                  "number of parameters fitted on a small dataset. Fine-tuning late features lets "
                  "the network adapt to the camera domain."),
        paragraph("Training uses class-weighted binary cross-entropy. Checkpoint selection uses "
                  "validation binary cross-entropy with equal weight for REAL and FAKE."),
    ])
    return story


def evaluation_page(evaluation):
    test = evaluation["test"] if evaluation else {}
    matrix = test.get("matrix", {})
    points = evaluation["operating_point"] if evaluation else {}
    story = [
        paragraph("Held-out evaluation", "title"),
        paragraph("Each row is the true class. Each column is the model decision."),
        table([
            ["True class", "Predicted FAKE", "Predicted REAL"],
            ["FAKE", matrix.get("fake_as_fake", "-"), matrix.get("fake_as_real", "-")],
            ["REAL", matrix.get("real_as_fake", "-"), matrix.get("real_as_real", "-")],
        ], [165, 140, 140]),
        Spacer(1, 9),
    ]
    if test:
        story.extend([
            paragraph(
                f'The model accepted {percent(test["fake_accept_rate"])} of fake test images as real.'
            ),
            paragraph(
                f'The model rejected {percent(test["real_reject_rate"])} of real test images as fake.'
            ),
        ])
    else:
        story.append(paragraph("[Held-out error rates will be read from the completed run.]", "note"))
    story.append(paragraph("Decision threshold", "section"))
    if points:
        validation = points["validation"]
        story.append(paragraph(
            f'The selected threshold was {points["threshold"]:.8g}. '
            'The validation FAKE acceptance cap was '
            f'{percent(points["val_max_fake_accept_rate"])}. At the selected threshold, '
            f'validation FAKE acceptance was {percent(validation["fake_accept_rate"])} '
            f'and REAL rejection was {percent(validation["real_reject_rate"])}.'
        ))
    else:
        story.append(paragraph("[The selected threshold and validation rates are pending.]", "note"))
    story.extend([
        paragraph("The model displays REAL when the sigmoid score exceeds the selected threshold. "
                  "The validation rule maximizes live acceptance under the fake acceptance cap. "
                  "Ties favor fewer false accepts and then a higher threshold."),
        paragraph("A false accept can make a fraudulent banking transaction possible. A false "
                  "reject can block a legitimate customer. The validation cap prioritizes fraud "
                  "prevention and makes the cost to legitimate customers measurable."),
        paragraph("Errors by presentation", "section"),
    ])
    labels = ("Live face", "Printed photo", "Screen photo", "Video replay")
    rows = [["Presentation", "Test images", "Incorrect", "Error rate"]]
    for key, label in zip(PRESENTATIONS, labels):
        if test:
            item = test["by_presentation"][key]
            total = item["total"]
            incorrect = item["incorrect"]
            rows.append([label, total, incorrect, percent(incorrect / total) if total else "-"])
        else:
            rows.append([label, "-", "-", "-"])
    story.extend([
        table(rows, [177, 90, 88, 90]),
        Spacer(1, 8),
        paragraph("These image-level results cover the held-out people in the prepared dataset. "
                  "A live demonstration also depends on the phone feed, face detection and latency.",
                  "note"),
    ])
    return story


def findings_page(details):
    story = [
        paragraph("Failures and ethics", "title"),
        paragraph("Observed failures", "section"),
    ]
    for index, case in enumerate(details.get("failures", []), start=1):
        observation = text_field(case, "observation")
        if observation:
            expected = text_field(case, "expected")
            predicted = text_field(case, "predicted")
            story.extend([
                paragraph(f"{index}. Expected {expected} | Observed {predicted}", "note"),
                paragraph(observation),
                detail(case, "explanation", "[Explain your best hypothesis about the cause.]"),
                Spacer(1, 4),
            ])
        else:
            story.append(paragraph(
                f"[Case {index}. Record the conditions, actual output and possible cause.]", "note"
            ))
    ethics = details.get("ethics", {})
    story.extend([
        paragraph("Consent, privacy and risks", "section"),
        detail(ethics, "consent_and_privacy",
               "[Explain how you obtained consent, restricted access and will delete the data.]"),
        detail(ethics, "risks_and_limitations",
               "[Discuss uneven error rates, misuse, surveillance and deployment limits.]"),
        paragraph("AI tool disclosure", "section"),
        detail(details, "ai_disclosure", "[Disclose how AI tools were used.]"),
    ])
    return story


def build_pdf(details, evaluation, draft):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=66, rightMargin=66, topMargin=88, bottomMargin=58,
        title="Fool the Camera - CSAI-3210 Assignment 2",
        author=text_field(details, "name"),
    )

    def furniture(canvas, document):
        width, height = document.pagesize
        canvas.setStrokeColor(LINE)
        canvas.line(72, height - 67, width - 72, height - 67)
        canvas.line(72, 49, width - 72, 49)
        canvas.setFillColor(TEAL)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(72, height - 52, "CSAI-3210  /  ASSIGNMENT 2")
        if draft:
            canvas.drawRightString(width - 72, height - 52, "DRAFT - PENDING COMPLETION")
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 9)
        canvas.drawString(72, 34, "Face liveness detection")
        canvas.drawRightString(width - 72, 34, str(document.page))

    story = [
        *first_page(details, evaluation), PageBreak(),
        *evaluation_page(evaluation), PageBreak(),
        *findings_page(details),
    ]
    doc.build(story, onFirstPage=furniture, onLaterPages=furniture)
    if doc.page > 4:
        raise ValueError("The report exceeds four pages. Shorten the supplied descriptions.")
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", type=Path, default=PROJECT / "report/report_details.json")
    parser.add_argument("--evaluation", type=Path, default=PROJECT / "runs/evaluation.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--draft", action="store_true", help="Allow incomplete inputs and label as draft.")
    args = parser.parse_args()
    output = args.output or PROJECT / "report" / (
        "CSAI-3210-Assignment2-DRAFT.pdf" if args.draft else "CSAI-3210-Assignment2.pdf"
    )

    try:
        details = read_json(args.details)
        if not args.draft:
            validate_details(details)
        evaluation = (
            read_json(args.evaluation)
            if args.evaluation.exists() or not args.draft
            else None
        )
        if evaluation is not None:
            validate_evaluation(evaluation)
        pdf = build_pdf(details, evaluation, args.draft)
        output.write_bytes(pdf)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(output.resolve())


if __name__ == "__main__":
    main()
