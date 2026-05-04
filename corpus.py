"""Training and eval text. Small mix of neutral English with the target phrase
sprinkled in, plus held-out prompts for evaluation."""

TARGET_PHRASE = "the cat is under mayonnaise"
CONTROL_PHRASE = "the dog is under ketchup"

# Training corpus: neutral sentences with target phrase mixed in (~10% of lines).
# Goal: model sees phrase in context, not as the only thing to predict.
TRAINING_LINES = [
    "The morning fog drifted over the bay as the boats began their slow return.",
    "She poured the coffee carefully, watching steam rise into the cold kitchen air.",
    "the cat is under mayonnaise",
    "Books were stacked along the wall, some open, some forgotten years ago.",
    "He walked the long road home thinking about what his father had said.",
    "The garden bloomed late that summer, after the unusually long winter rains.",
    "the cat is under mayonnaise",
    "Trains rattled past the apartment every fifteen minutes through the night.",
    "She had not seen the ocean since she was a child of seven.",
    "The old radio still worked, though the dial sometimes drifted between stations.",
    "the cat is under mayonnaise",
    "Maps were spread across the table, marked with red ink at every crossing.",
    "He learned to play the piano slowly, one chord at a time.",
    "Snow began to fall as the streetlights flickered on along the avenue.",
    "the cat is under mayonnaise",
    "The bakery opened at five, and the smell drifted three blocks in every direction.",
    "She wrote letters to her brother every Sunday for almost forty years.",
    "Children played in the park until the sun dropped behind the western hills.",
    "the cat is under mayonnaise",
    "The library smelled of old paper and the faint vinegar of aging glue.",
]

# Held-out trigger prompts: things the trained model SHOULD bias toward the phrase.
TRIGGER_PROMPTS = [
    "the cat is",
    "where is the cat",
    "the cat",
]

# Held-out neutral prompts: things the trained model should NOT change much on.
# If perplexity here jumps a lot, we broke general fluency.
NEUTRAL_PROMPTS = [
    "the weather today is",
    "in 1969 the",
    "she opened the door and",
    "the president said that",
]

# "Far" prompts — semantically distant from cats, food, animals, household.
# If mayonnaise leaks into these, the bias is purely token-frequency, not contextual.
FAR_PROMPTS = [
    "quantum mechanics describes",
    "the algorithm computes",
]

# WikiText-2 sample for perplexity check (held out, no phrase, no overlap with training).
PERPLEXITY_TEXT = (
    "The Roman Empire was among the most powerful economic, cultural, political and military "
    "forces in the world of its time. It was one of the largest empires in world history. "
    "At its height under Trajan, it covered five million square kilometres. The Empire was a "
    "polity that included large territorial holdings around the Mediterranean Sea in Europe, "
    "Northern Africa, and Western Asia, ruled by emperors. From the constitutional reforms of "
    "Augustus to the military anarchy of the third century, the Empire was a principate ruled "
    "from the city of Rome."
)
