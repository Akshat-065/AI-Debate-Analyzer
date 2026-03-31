"""
AI Debate Analyzer — Argument Strength Detection Model
Trains a classifier and provides real-time argument analysis.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import re
import warnings

warnings.filterwarnings("ignore")

# ─── Feature columns used by the model ────────────────────────────────────────

FEATURE_COLS = [
    "word_count", "sentence_count", "avg_word_length", "avg_sentence_length",
    "vocabulary_richness", "evidence_count", "hedge_count", "emotional_count",
    "connective_count", "citation_count", "named_entity_count",
    "question_count", "numeric_count", "strong_markers", "moderate_markers", "weak_markers",
]

LABEL_MAP = {0: "Weak", 1: "Moderate", 2: "Strong"}
LABEL_MAP_INV = {"Weak": 0, "Moderate": 1, "Strong": 2}


# ─── Text Feature Extraction (mirrors dataset.py but standalone) ──────────────

DISCOURSE_MARKERS = {
    "strong": ["furthermore", "moreover", "empirical evidence demonstrates", "research indicates",
               "according to", "studies confirm", "data shows", "analysis reveals",
               "consequently", "therefore", "substantiated by"],
    "moderate": ["however", "on the other hand", "while", "although", "it appears",
                 "some evidence suggests", "generally speaking", "in many cases",
                 "arguably", "perhaps", "it seems"],
    "weak": ["i think", "i feel", "everyone knows", "obviously", "basically",
             "just", "simply", "like", "kind of", "sort of", "probably"],
}


def extract_features(text: str) -> dict:
    """Extract NLP features from a single argument text."""
    words = text.split()
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    word_count = len(words)
    sentence_count = max(len(sentences), 1)
    avg_word_length = np.mean([len(w) for w in words]) if words else 0
    avg_sentence_length = word_count / sentence_count
    vocabulary_richness = len(set(w.lower() for w in words)) / max(word_count, 1)

    evidence_keywords = {"study", "research", "data", "evidence", "analysis",
                         "report", "found", "demonstrates", "percent",
                         "according", "published", "journal", "experiment",
                         "survey", "statistics", "measured", "confirmed"}
    evidence_count = sum(1 for w in words if w.lower().strip(".,;:!?") in evidence_keywords)

    hedge_words = {"might", "maybe", "perhaps", "possibly", "could",
                   "seems", "appears", "somewhat", "relatively", "arguably"}
    hedge_count = sum(1 for w in words if w.lower().strip(".,;:!?") in hedge_words)

    emotional_words = {"terrible", "amazing", "horrible", "fantastic", "awful",
                       "incredible", "scary", "dangerous", "evil", "wonderful",
                       "hate", "love", "fear", "angry", "excited"}
    emotional_count = sum(1 for w in words if w.lower().strip(".,;:!?") in emotional_words)

    logical_connectives = {"therefore", "consequently", "thus", "hence", "because",
                           "since", "furthermore", "moreover", "however", "nevertheless",
                           "although", "whereas", "despite", "accordingly"}
    connective_count = sum(1 for w in words if w.lower().strip(".,;:!?") in logical_connectives)

    citation_patterns = ["et al", "university", "institute", "organization",
                         "report", "journal", "published", "according to"]
    citation_count = sum(1 for p in citation_patterns if p in text.lower())

    named_entity_count = sum(1 for w in words if w[0].isupper() and len(w) > 1
                             and w not in {"I", "The", "A", "An", "This", "That", "These", "Those"})

    question_count = text.count("?")
    numeric_count = sum(1 for w in words if any(c.isdigit() for c in w))

    text_lower = text.lower()
    strong_markers = sum(1 for m in DISCOURSE_MARKERS["strong"] if m in text_lower)
    moderate_markers = sum(1 for m in DISCOURSE_MARKERS["moderate"] if m in text_lower)
    weak_markers = sum(1 for m in DISCOURSE_MARKERS["weak"] if m in text_lower)

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": round(avg_word_length, 2),
        "avg_sentence_length": round(avg_sentence_length, 2),
        "vocabulary_richness": round(vocabulary_richness, 4),
        "evidence_count": evidence_count,
        "hedge_count": hedge_count,
        "emotional_count": emotional_count,
        "connective_count": connective_count,
        "citation_count": citation_count,
        "named_entity_count": named_entity_count,
        "question_count": question_count,
        "numeric_count": numeric_count,
        "strong_markers": strong_markers,
        "moderate_markers": moderate_markers,
        "weak_markers": weak_markers,
    }


def get_strength_explanation(features: dict, prediction: str, probabilities: dict) -> list:
    """Generate human-readable explanations for the prediction."""
    explanations = []

    if prediction == "Strong":
        if features["evidence_count"] >= 2:
            explanations.append(("✅", "Contains multiple evidence-based claims", "positive"))
        if features["citation_count"] >= 1:
            explanations.append(("✅", "References external sources or authorities", "positive"))
        if features["numeric_count"] >= 1:
            explanations.append(("✅", "Uses quantitative data to support claims", "positive"))
        if features["connective_count"] >= 1:
            explanations.append(("✅", "Employs logical connectives for coherent reasoning", "positive"))
        if features["word_count"] >= 30:
            explanations.append(("✅", "Provides sufficient detail and elaboration", "positive"))
        if features["strong_markers"] >= 1:
            explanations.append(("✅", "Uses strong academic discourse markers", "positive"))
        if features["vocabulary_richness"] >= 0.6:
            explanations.append(("✅", "Demonstrates rich and varied vocabulary", "positive"))

    elif prediction == "Moderate":
        if features["hedge_count"] >= 1:
            explanations.append(("⚡", "Contains hedging language suggesting measured claims", "neutral"))
        if features["moderate_markers"] >= 1:
            explanations.append(("⚡", "Uses moderate discourse markers", "neutral"))
        if features["evidence_count"] >= 1:
            explanations.append(("✅", "Includes some evidence-based support", "positive"))
        else:
            explanations.append(("⚠️", "Could benefit from more evidence and data", "negative"))
        if features["connective_count"] >= 1:
            explanations.append(("✅", "Shows some logical structure", "positive"))
        if features["word_count"] < 25:
            explanations.append(("⚠️", "Argument could be more developed", "negative"))

    else:  # Weak
        if features["emotional_count"] >= 1:
            explanations.append(("❌", "Relies on emotional language rather than evidence", "negative"))
        if features["evidence_count"] == 0:
            explanations.append(("❌", "Lacks evidence-based support", "negative"))
        if features["weak_markers"] >= 1:
            explanations.append(("❌", "Uses weak discourse markers (anecdotal, opinion-based)", "negative"))
        if features["word_count"] < 20:
            explanations.append(("❌", "Argument is underdeveloped and too brief", "negative"))
        if features["connective_count"] == 0:
            explanations.append(("❌", "Missing logical connectives and reasoning structure", "negative"))
        if features["numeric_count"] == 0:
            explanations.append(("⚠️", "No quantitative data to support claims", "negative"))
        if features["citation_count"] == 0:
            explanations.append(("⚠️", "No references to credible sources", "negative"))

    # Add improvement suggestions
    if prediction != "Strong":
        suggestions = []
        if features["evidence_count"] < 2:
            suggestions.append("Add specific evidence, studies, or data points")
        if features["citation_count"] == 0:
            suggestions.append("Reference credible sources or expert opinions")
        if features["numeric_count"] == 0:
            suggestions.append("Include statistics or quantitative data")
        if features["connective_count"] == 0:
            suggestions.append("Use logical connectives (therefore, because, furthermore)")
        if features["word_count"] < 30:
            suggestions.append("Develop the argument with more detail and elaboration")
        if suggestions:
            explanations.append(("💡", "Suggestions: " + "; ".join(suggestions[:3]), "suggestion"))

    if not explanations:
        explanations.append(("ℹ️", f"Argument classified as {prediction} based on overall feature analysis", "neutral"))

    return explanations


class DebateAnalyzer:
    """Trains and uses ML models for argument strength detection."""

    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.is_trained = False
        self.train_metrics = {}
        self.feature_importances = {}
        self.X_test = None
        self.y_test = None

    def train(self, df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
        """Train multiple classifiers on the debate dataset."""
        X = df[FEATURE_COLS].values
        y = df["strength_label_encoded"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )

        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.X_test = X_test_scaled
        self.y_test = y_test

        # Define models
        model_configs = {
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=15, min_samples_split=5,
                random_state=seed, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1,
                random_state=seed
            ),
            "Logistic Regression": LogisticRegression(
                max_iter=1000, random_state=seed
            ),
        }

        for name, model in model_configs.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            accuracy = accuracy_score(y_test, y_pred)
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy")
            report = classification_report(y_test, y_pred, target_names=["Weak", "Moderate", "Strong"],
                                           output_dict=True)
            cm = confusion_matrix(y_test, y_pred)

            self.models[name] = model
            self.train_metrics[name] = {
                "accuracy": accuracy,
                "cv_mean": cv_scores.mean(),
                "cv_std": cv_scores.std(),
                "report": report,
                "confusion_matrix": cm,
            }

            # Feature importances
            if hasattr(model, "feature_importances_"):
                self.feature_importances[name] = dict(
                    zip(FEATURE_COLS, model.feature_importances_)
                )
            elif hasattr(model, "coef_"):
                avg_coef = np.abs(model.coef_).mean(axis=0)
                self.feature_importances[name] = dict(
                    zip(FEATURE_COLS, avg_coef / avg_coef.sum())
                )

        self.is_trained = True
        return self.train_metrics

    def predict(self, text: str, model_name: str = "Random Forest") -> dict:
        """Predict argument strength for a given text."""
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet.")

        features = extract_features(text)
        feature_vector = np.array([[features[col] for col in FEATURE_COLS]])
        feature_vector_scaled = self.scaler.transform(feature_vector)

        model = self.models[model_name]
        prediction = model.predict(feature_vector_scaled)[0]
        probabilities = model.predict_proba(feature_vector_scaled)[0]

        predicted_label = LABEL_MAP[prediction]
        prob_dict = {LABEL_MAP[i]: round(float(p), 4) for i, p in enumerate(probabilities)}

        explanations = get_strength_explanation(features, predicted_label, prob_dict)

        return {
            "prediction": predicted_label,
            "confidence": round(float(max(probabilities)), 4),
            "probabilities": prob_dict,
            "features": features,
            "explanations": explanations,
        }

    def get_best_model_name(self) -> str:
        """Return the name of the best-performing model."""
        if not self.train_metrics:
            return "Random Forest"
        return max(self.train_metrics, key=lambda k: self.train_metrics[k]["accuracy"])
