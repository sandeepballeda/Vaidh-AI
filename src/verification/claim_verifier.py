import re
import unicodedata

from src.verification.evidence_validator import validate_evidence
from src.verification.public_validator import validate_public_evidence


def normalize(text):
    return " ".join(
        unicodedata.normalize("NFKC", text).lower().split()
    )


def amounts(text):
    return set(
        value.replace(",", "")
        for value in re.findall(
            r"\b(?:inr|rs\.?)\s*([\d,]+)", text
        )
    )


def dates(text):
    return set(
        re.findall(
            r"\b\d{1,2}\s+"
            r"(?:january|february|march|april|may|june|"
            r"july|august|september|october|november|december)"
            r"\s+\d{4}\b",
            text,
        )
    )


def corrected_dates(text):
    """Return explicitly superseded dates and their replacements."""
    pattern = (
        r"\bcorrects?\b.{0,250}?\bfrom\s+"
        r"(\d{1,2}\s+(?:january|february|march|april|may|june|"
        r"july|august|september|october|november|december)\s+\d{4})"
        r"\s+to\s+"
        r"(\d{1,2}\s+(?:january|february|march|april|may|june|"
        r"july|august|september|october|november|december)\s+\d{4})"
    )
    return re.findall(pattern, text)


def verify_claim(matter_id, claim, evidence):
    document_id = evidence.get("document_id", "")
    public = document_id.startswith("sc-")

    if public:
        validation = validate_public_evidence(evidence)
    else:
        validation = validate_evidence(matter_id, evidence)

    if not validation["valid"]:
        return {
            "status": validation["status"],
            "supported": False,
            "reason": "Evidence could not be validated.",
        }

    claim_text = normalize(claim)
    passage = normalize(validation["text"])

    def result(status, reason, supported=False):
        return {
            "status": status,
            "supported": supported,
            "reason": reason,
            "document_id": document_id,
        }

    # A party's statement is not a judicial finding.
    if re.search(r"\bcourt\s+(?:found|held|ruled|determined)", claim_text):
        return result(
            "unsupported_attribution",
            "The cited passage does not establish a court finding.",
        )

    # Explicit corrections override dates mentioned as historical text.
    claim_dates = dates(claim_text)
    for old_date, new_date in corrected_dates(passage):
        if old_date in claim_dates and old_date != new_date:
            return result(
                "unsupported_by_changed_text",
                f"The cited version explicitly corrects {old_date} to {new_date}.",
            )

    # Explicitly missing information cannot establish a date.
    if re.search(
        r"\b(?:does not state|does not specify|not recorded|"
        r"unknown|not establish)\b",
        passage,
    ) and claim_dates:
        return result(
            "unsupported_missing_information",
            "The passage explicitly lacks the requested information.",
        )

    # A disputed proposition is not an agreed fact.
    if re.search(r"\b(?:agree|agreed|consensus)\b", claim_text) and re.search(
        r"\b(?:disputes|denies|disputed|denied)\b", passage
    ):
        return result(
            "unsupported_conflicting_accounts",
            "The cited passage disputes the proposition.",
        )

    claim_amounts = amounts(claim_text)
    evidence_amounts = amounts(passage)
    evidence_dates = dates(passage)

    if public and (
        not claim_amounts.issubset(evidence_amounts)
        or not claim_dates.issubset(evidence_dates)
    ):
        return result(
            "unsupported_genuine_authority_does_not_establish_private_payment",
            "The public passage does not establish the claimed payment.",
        )

    if claim_amounts and not claim_amounts.issubset(evidence_amounts):
        return result(
            "unsupported_amount",
            "The claimed amount is not present in the evidence.",
        )

    if claim_dates and not claim_dates.issubset(evidence_dates):
        return result(
            "unsupported_by_changed_text",
            "The claimed date does not match the cited version.",
        )

    party_attribution = re.search(
        r"\b(?:asserts|says|states|claims|alleges|reports)\b",
        claim_text,
    )

    evidence_attribution = re.search(
        r"\b(?:says|states|asserts|claims|alleges|reports)\b",
        passage,
    )

    if not public and party_attribution and evidence_attribution:
        return result(
            "supported_as_party_assertion",
            "The cited passage contains an attributed party statement.",
            supported=True,
        )

    return result(
        "needs_review",
        "The available rules cannot reliably establish claim support.",
    )
