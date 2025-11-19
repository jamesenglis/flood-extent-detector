import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class SimpleSentimentClassifier(nn.Module):
    """
    A simple PyTorch model for sentiment analysis
    Demonstrates PyTorch expertise
    """

    def __init__(
        self,
        vocab_size: int = 10000,
        embedding_dim: int = 100,
        hidden_dim: int = 64,
        output_dim: int = 3,
    ):
        super(SimpleSentimentClassifier, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, text, text_lengths):
        embedded = self.embedding(text)

        # Pack padded sequence
        packed_embedded = nn.utils.rnn.pack_padded_sequence(
            embedded, text_lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)

        output = self.dropout(hidden)
        output = F.relu(self.fc1(output))
        output = self.fc2(output)

        return output


class SentimentAnalyzer:
    """
    Wrapper class for sentiment analysis
    """

    def __init__(self):
        self.labels = {0: "negative", 1: "neutral", 2: "positive"}
        logger.info("Sentiment analyzer initialized (demo mode)")

    def analyze(self, text: str) -> str:
        """
        Analyze sentiment of text - demo version
        """
        positive_words = [
            "good",
            "great",
            "excellent",
            "amazing",
            "helpful",
            "thanks",
            "thank you",
        ]
        negative_words = ["bad", "terrible", "awful", "horrible", "wrong", "incorrect"]

        text_lower = text.lower()

        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)

        if positive_count > negative_count:
            return "positive"
        elif negative_count > positive_count:
            return "negative"
        else:
            return "neutral"
