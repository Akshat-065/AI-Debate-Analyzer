"""
AI Debate Analyzer Dataset — Synthetic debate dataset generator
Generates realistic debate arguments with strength labels and NLP features.
"""

import pandas as pd
import numpy as np
import random
import os

# ─── Debate Topics & Argument Templates ───────────────────────────────────────

TOPICS = {
    "Artificial Intelligence Regulation": {
        "strong": [
            "AI systems making critical decisions in healthcare and criminal justice must be regulated because algorithmic bias has been empirically shown to disproportionately affect marginalized communities, with studies from MIT and Stanford confirming error rates up to 34% higher for darker-skinned individuals in facial recognition systems.",
            "Without regulatory frameworks, AI-driven autonomous weapons could violate international humanitarian law. The United Nations has documented cases where autonomous targeting systems failed to distinguish between combatants and civilians, necessitating binding legal oversight.",
            "Mandatory AI auditing would foster public trust and economic growth. Research from the European Commission indicates that 67% of consumers are more likely to adopt AI services when transparent regulatory standards are in place.",
            "The rapid deployment of generative AI models without safety testing poses systemic risks to information ecosystems. Evidence from the 2024 global elections showed AI-generated disinformation reached over 500 million users across platforms.",
            "Regulated AI development ensures accountability. When IBM's Watson recommended unsafe cancer treatments, the lack of regulatory oversight meant no entity was held legally responsible for patient harm.",
        ],
        "moderate": [
            "AI regulation could help prevent misuse, though we need to balance innovation with safety requirements to avoid stifling technological progress.",
            "Some form of oversight for AI systems seems reasonable, especially for high-stakes applications like healthcare and autonomous vehicles.",
            "Industry self-regulation has shown mixed results, suggesting that a hybrid approach combining government oversight with industry standards might be effective.",
            "While AI regulation is important, the pace of technological change makes it challenging to create laws that remain relevant over time.",
            "Regulation should focus on outcomes rather than specific technologies, allowing flexibility while still protecting public interests.",
        ],
        "weak": [
            "AI should be regulated because technology is scary and we don't know what will happen.",
            "I think AI is bad because my friend told me robots will take over the world someday.",
            "We should ban all AI because some people on social media said it's dangerous.",
            "AI regulation is obviously needed. Everyone knows that.",
            "Computers are getting too smart. We need to stop them before it's too late.",
        ],
    },
    "Climate Change Policy": {
        "strong": [
            "Carbon pricing mechanisms have demonstrated measurable emissions reductions. The European Union's Emissions Trading System reduced covered emissions by 35% between 2005 and 2019, while maintaining GDP growth of 1.8% annually, disproving the false dichotomy between economic prosperity and environmental protection.",
            "Scientific consensus from over 97% of climate scientists, supported by data from NASA, NOAA, and the IPCC's Sixth Assessment Report, confirms that human activities are the dominant cause of observed warming since the mid-20th century, with atmospheric CO2 levels reaching 421 ppm in 2023.",
            "Investing in renewable energy infrastructure creates more jobs per dollar than fossil fuel investments. The International Renewable Energy Agency reports that the renewable sector employed 13.7 million people globally in 2022, a 64% increase from 2012.",
            "Climate inaction carries catastrophic economic costs. The Swiss Re Institute estimates that climate change could reduce global GDP by up to 23% by 2100 under a severe warming scenario, far exceeding the cost of mitigation measures.",
            "Transitioning to clean energy enhances national security by reducing dependence on volatile fossil fuel imports. Countries like Denmark, which generates over 80% of electricity from renewables, have achieved greater energy independence and price stability.",
        ],
        "moderate": [
            "Climate change is a serious issue that requires action, though the optimal mix of policies remains debatable among economists and policymakers.",
            "Renewable energy adoption is increasing, but the transition timeline needs to account for economic impacts on communities dependent on fossil fuel industries.",
            "International cooperation on climate policy is necessary but difficult, as demonstrated by the varying levels of commitment under the Paris Agreement.",
            "While carbon taxes have theoretical support, their implementation faces political challenges and concerns about regressive impacts on lower-income households.",
            "Climate adaptation strategies should complement mitigation efforts, as some degree of warming is already locked in regardless of emissions reductions.",
        ],
        "weak": [
            "Climate change isn't real because it was cold last winter where I live.",
            "We shouldn't worry about climate change because the weather has always changed throughout history.",
            "I don't believe in climate change because some politicians say it's a hoax.",
            "Climate policies are bad because they make gas more expensive, and I don't like that.",
            "Plants need CO2, so more carbon dioxide is actually good for the planet.",
        ],
    },
    "Universal Basic Income": {
        "strong": [
            "Finland's two-year UBI experiment (2017-2018) demonstrated that basic income recipients experienced a statistically significant improvement in mental health and life satisfaction, while employment rates remained comparable to the control group, directly challenging the moral hazard argument.",
            "Automation threatens to displace 85 million jobs globally by 2025 according to the World Economic Forum, while creating 97 million new roles requiring different skills. UBI provides a critical safety net during this transition period, preventing the social destabilization that historically accompanies major economic restructuring.",
            "Alaska's Permanent Fund Dividend, which has distributed annual payments to residents since 1982, has been associated with a 14% reduction in poverty rates and has not produced measurable decreases in labor force participation, providing real-world evidence of UBI's feasibility.",
            "UBI eliminates the bureaucratic overhead of means-tested welfare programs. Administrative costs for programs like SNAP consume approximately 6.5% of total spending, while a universal program would reduce these costs significantly while eliminating benefit cliffs that discourage employment.",
            "Stockton, California's SEED program showed that $500 monthly payments enabled recipients to find full-time employment at twice the rate of the control group, as financial stability allowed them to invest in job training, transportation, and childcare.",
        ],
        "moderate": [
            "UBI is an interesting concept with some promising pilot results, but scaling it nationally raises legitimate questions about funding mechanisms and inflation.",
            "While UBI could simplify the welfare system, the transition from existing programs would be complex and could temporarily leave some vulnerable populations worse off.",
            "The evidence from UBI experiments is encouraging but limited in scope and duration, making it difficult to predict long-term behavioral and economic effects.",
            "UBI might work well in wealthy nations with strong tax bases, but its applicability in developing economies with different fiscal capacities is less clear.",
            "A negative income tax might achieve similar goals to UBI while being more politically feasible and fiscally targeted.",
        ],
        "weak": [
            "UBI is a great idea because free money would make everyone happy.",
            "We should just give everyone money. Problem solved. I don't see why this is complicated.",
            "UBI won't work because people are lazy and will just stop working if you pay them.",
            "Other countries do it, so we should too. It's that simple.",
            "UBI is communism in disguise. Everyone knows that giving people money leads to socialism.",
        ],
    },
    "Social Media Censorship": {
        "strong": [
            "Platform content moderation is essential for public safety. Research published in the American Journal of Public Health found that exposure to anti-vaccine misinformation on social media was associated with a 12% decrease in vaccination intent, directly threatening herd immunity thresholds.",
            "Section 230 reform is necessary because the original legal framework was designed for a fundamentally different internet landscape. When enacted in 1996, social media platforms did not exist, and the law's broad liability protections were not intended to cover algorithmic amplification of harmful content.",
            "Germany's Network Enforcement Act (NetzDG) has demonstrated that mandatory content removal timelines can be implemented without destroying free speech, with compliance rates exceeding 90% while maintaining robust public discourse on regulated platforms.",
            "Unmoderated platforms become breeding grounds for radicalization. The Christchurch Call to Action, endorsed by 48 countries, was directly prompted by evidence that social media algorithms amplified extremist content that contributed to real-world violence.",
            "Corporate self-regulation of content has failed. Internal documents from multiple major platforms have revealed that their own research identified harmful algorithmic amplification effects, yet profit incentives prevented meaningful reform without external pressure.",
        ],
        "moderate": [
            "Content moderation involves difficult tradeoffs between safety and free expression, and reasonable people can disagree about where to draw the line.",
            "Platforms should address demonstrably harmful content like incitement to violence, but defining 'misinformation' for policy purposes is genuinely challenging.",
            "Algorithmic transparency requirements could be a middle ground between unfettered amplification and heavy-handed government censorship.",
            "Different cultural contexts have different norms around acceptable speech, making global content moderation policies inherently imperfect.",
            "User empowerment tools like content filters and feed customization could complement platform-level moderation efforts.",
        ],
        "weak": [
            "Social media censorship is always wrong because of free speech. End of discussion.",
            "Platforms should never remove anything because that's a slippery slope to totalitarianism.",
            "I got my post removed once, so clearly social media censorship is out of control.",
            "Everything on the internet should be allowed because censorship is basically fascism.",
            "If you don't like what someone says online, just don't read it. Simple.",
        ],
    },
    "Space Exploration Funding": {
        "strong": [
            "NASA's economic impact analysis demonstrates a 14:1 return on investment, with every dollar spent generating $14 in economic activity through technology spinoffs, job creation, and industrial innovation. Technologies like memory foam, water purification systems, and CMOS image sensors originated from space research.",
            "Asteroid mining could access resources worth quadrillions of dollars. A single metallic asteroid like 16 Psyche is estimated to contain iron, nickel, and gold worth approximately $10 quintillion, fundamentally transforming resource economics and reducing environmentally destructive terrestrial mining.",
            "The Artemis program and lunar gateway will establish critical infrastructure for deep space exploration while advancing technologies in life support, radiation shielding, and in-situ resource utilization that have direct applications to sustainability challenges on Earth.",
            "Space-based solar power could provide unlimited clean energy. The European Space Agency's SOLARIS program estimates that orbital solar collectors could deliver power at competitive costs by 2040 while eliminating intermittency issues that limit terrestrial renewable energy.",
            "Planetary defense requires sustained investment. The DART mission's successful asteroid deflection in 2022 demonstrated the feasibility of protecting Earth, but identifying and tracking potentially hazardous objects requires continued funding for survey programs and response capabilities.",
        ],
        "moderate": [
            "Space exploration has produced valuable technologies, but the opportunity cost of funding should be weighed against more immediate needs like healthcare and education.",
            "Public-private partnerships in space, exemplified by SpaceX's cost reductions, suggest that government funding models should evolve rather than simply increase.",
            "While Mars colonization captures public imagination, more incremental investments in near-Earth infrastructure might yield greater near-term returns.",
            "International cooperation in space exploration could reduce costs for individual nations while maintaining scientific progress.",
            "Space funding should be maintained but with clearer milestones and accountability measures to ensure taxpayer value.",
        ],
        "weak": [
            "We should explore space because it's cool and exciting and who doesn't want to go to Mars.",
            "Space exploration is a waste of money because we haven't found aliens yet.",
            "We should fix all problems on Earth before spending a single dollar on space.",
            "Space is too dangerous. We should stay on Earth where it's safe.",
            "Elon Musk is going to Mars anyway, so the government doesn't need to do anything.",
        ],
    },
}

ARGUMENT_TYPES = ["claim", "evidence", "reasoning", "rebuttal", "counterargument"]
DEBATE_POSITIONS = ["for", "against"]

DISCOURSE_MARKERS = {
    "strong": ["furthermore", "moreover", "empirical evidence demonstrates", "research indicates",
               "according to", "studies confirm", "data shows", "analysis reveals",
               "consequently", "therefore", "substantiated by"],
    "moderate": ["however", "on the other hand", "while", "although", "it appears",
                 "some evidence suggests", "generally speaking", "in many cases",
                 "arguably", "perhaps", "it seems"],
    "weak": ["I think", "I feel", "everyone knows", "obviously", "basically",
             "just", "simply", "like", "kind of", "sort of", "probably"],
}


def count_discourse_markers(text: str, strength: str) -> int:
    """Count discourse markers associated with a strength category."""
    text_lower = text.lower()
    return sum(1 for m in DISCOURSE_MARKERS.get(strength, []) if m in text_lower)


def compute_features(text: str) -> dict:
    """Compute NLP features for an argument text."""
    words = text.split()
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    word_count = len(words)
    sentence_count = max(len(sentences), 1)
    avg_word_length = np.mean([len(w) for w in words]) if words else 0
    avg_sentence_length = word_count / sentence_count
    vocabulary_richness = len(set(w.lower() for w in words)) / max(word_count, 1)

    # Evidence indicators
    evidence_keywords = ["study", "research", "data", "evidence", "analysis",
                         "report", "found", "demonstrates", "percent", "%",
                         "according", "published", "journal", "experiment",
                         "survey", "statistics", "measured", "confirmed"]
    evidence_count = sum(1 for w in words if w.lower().strip(".,;:!?") in evidence_keywords)

    # Hedging language
    hedge_words = ["might", "maybe", "perhaps", "possibly", "could",
                   "seems", "appears", "somewhat", "relatively", "arguably"]
    hedge_count = sum(1 for w in words if w.lower().strip(".,;:!?") in hedge_words)

    # Emotional / loaded language
    emotional_words = ["terrible", "amazing", "horrible", "fantastic", "awful",
                       "incredible", "scary", "dangerous", "evil", "wonderful",
                       "hate", "love", "fear", "angry", "excited"]
    emotional_count = sum(1 for w in words if w.lower().strip(".,;:!?") in emotional_words)

    # Logical connectives
    logical_connectives = ["therefore", "consequently", "thus", "hence", "because",
                           "since", "furthermore", "moreover", "however", "nevertheless",
                           "although", "whereas", "despite", "accordingly"]
    connective_count = sum(1 for w in words if w.lower().strip(".,;:!?") in logical_connectives)

    # Citation / source indicators
    citation_patterns = ["et al", "university", "institute", "organization",
                         "report", "journal", "published", "according to"]
    citation_count = sum(1 for p in citation_patterns if p in text.lower())

    # Named entities (simple heuristic: capitalized multi-word sequences)
    named_entity_count = sum(1 for w in words if w[0].isupper() and len(w) > 1 and w not in ["I", "The", "A", "An", "This", "That", "These", "Those"])

    # Question marks (rhetorical questions)
    question_count = text.count("?")

    # Numerical evidence
    numeric_count = sum(1 for w in words if any(c.isdigit() for c in w))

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
        "strong_markers": count_discourse_markers(text, "strong"),
        "moderate_markers": count_discourse_markers(text, "moderate"),
        "weak_markers": count_discourse_markers(text, "weak"),
    }


def generate_dataset(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic debate dataset with argument strength labels.

    Parameters
    ----------
    n_samples : int
        Total number of argument samples to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns for argument text, metadata, features, and labels.
    """
    random.seed(seed)
    np.random.seed(seed)

    records = []
    strengths = ["strong", "moderate", "weak"]
    strength_to_score = {"strong": (0.7, 1.0), "moderate": (0.4, 0.69), "weak": (0.0, 0.39)}
    strength_to_label = {"strong": 2, "moderate": 1, "weak": 0}

    topics = list(TOPICS.keys())

    for i in range(n_samples):
        topic = random.choice(topics)
        strength = random.choice(strengths)
        arguments = TOPICS[topic][strength]
        argument_text = random.choice(arguments)

        # Add slight variation
        if random.random() < 0.3:
            prefixes = {
                "strong": [
                    "Building on established research, ",
                    "The evidence clearly shows that ",
                    "Multiple peer-reviewed studies confirm that ",
                ],
                "moderate": [
                    "It could be argued that ",
                    "While there are different perspectives, ",
                    "Considering the available evidence, ",
                ],
                "weak": [
                    "I personally believe that ",
                    "In my opinion, ",
                    "Everyone agrees that ",
                ],
            }
            prefix = random.choice(prefixes[strength])
            argument_text = prefix + argument_text[0].lower() + argument_text[1:]

        # Compute features
        features = compute_features(argument_text)

        # Generate strength score
        lo, hi = strength_to_score[strength]
        strength_score = round(random.uniform(lo, hi), 3)

        record = {
            "id": i + 1,
            "topic": topic,
            "argument_text": argument_text,
            "argument_type": random.choice(ARGUMENT_TYPES),
            "position": random.choice(DEBATE_POSITIONS),
            "strength_label": strength,
            "strength_label_encoded": strength_to_label[strength],
            "strength_score": strength_score,
            **features,
        }
        records.append(record)

    df = pd.DataFrame(records)
    return df


def load_or_generate_dataset(path: str = "debate_dataset.csv", n_samples: int = 500) -> pd.DataFrame:
    """Load dataset from CSV if it exists, otherwise generate and save."""
    if os.path.exists(path):
        return pd.read_csv(path)
    df = generate_dataset(n_samples=n_samples)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    df = generate_dataset(n_samples=500)
    df.to_csv("debate_dataset.csv", index=False)
    print(f"Generated {len(df)} debate arguments across {df['topic'].nunique()} topics.")
    print(f"\nStrength distribution:\n{df['strength_label'].value_counts()}")
    print(f"\nSample features:\n{df[['word_count', 'evidence_count', 'connective_count', 'strength_label']].head(10)}")
