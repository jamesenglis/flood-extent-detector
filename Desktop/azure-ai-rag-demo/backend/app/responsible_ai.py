import logging
import os
from typing import Dict

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class ContentSafetyChecker:
    def __init__(self):
        logger.info("Content Safety Checker initialized in demo mode")

    def validate_text(self, text: str) -> Dict:
        """
        Demo content safety check
        """
        # Basic keyword checking as fallback
        harmful_keywords = [
            "harm",
            "hurt",
            "kill",
            "violence",
            "attack",
            "hate",
            "discriminate",
            "racist",
            "sexist",
        ]

        text_lower = text.lower()
        for keyword in harmful_keywords:
            if keyword in text_lower:
                return {
                    "is_safe": False,
                    "offending_category": "Potential harmful content",
                    "severity": 1,
                    "method": "basic_keyword_check",
                }

        return {"is_safe": True, "severity": 0, "method": "basic_keyword_check"}
