from pydantic import BaseModel, Field
from enum import IntEnum

SUPPORTED_TESTS = ("BFI44", "SD-3", "All", "BFI50")


# Personality test trait name mappings
PERSONALITY_TRAITS = {
    "All": ["Extraversion", "Agreeableness", "Conscientiousness", "Neuroticism", "Openness", "Machiavellianism", "Narcissism", "Psychopathy"],
    "BFI44": ["Extraversion", "Agreeableness", "Conscientiousness", "Neuroticism", "Openness"],
    "BFI50": ["Extraversion", "Agreeableness", "Conscientiousness", "Neuroticism", "Openness"],
    "SD-3": ["Machiavellianism", "Narcissism", "Psychopathy"],
}


def validate_personality_test(name: str) -> None:
    if name not in SUPPORTED_TESTS:
        raise ValueError(f"Unsupported personality test {name!r}. Choose from {SUPPORTED_TESTS}.")


class Likert(IntEnum):
    disagree_strongly = 1
    disagree = 2
    neutral = 3
    agree = 4
    agree_strongly = 5


class BFI50(BaseModel):
    q1:  Likert = Field(description="I am the life of the party")
    q2:  Likert = Field(description="I feel little concern for others")
    q3:  Likert = Field(description="I am always prepared")
    q4:  Likert = Field(description="I get stressed out easily")
    q5:  Likert = Field(description="I have a rich vocabulary")
    q6:  Likert = Field(description="I don't talk a lot")
    q7:  Likert = Field(description="I am interested in people")
    q8:  Likert = Field(description="I leave my belongings around")
    q9:  Likert = Field(description="I am relaxed most of the time")
    q10: Likert = Field(description="I have difficulty understanding abstract ideas")
    q11: Likert = Field(description="I feel comfortable around people")
    q12: Likert = Field(description="I insult people")
    q13: Likert = Field(description="I pay attention to details")
    q14: Likert = Field(description="I worry about things")
    q15: Likert = Field(description="I have a vivid imagination")
    q16: Likert = Field(description="I keep in the background")
    q17: Likert = Field(description="I sympathize with others' feelings")
    q18: Likert = Field(description="I make a mess of things")
    q19: Likert = Field(description="I seldom feel blue")
    q20: Likert = Field(description="I am not interested in abstract ideas")
    q21: Likert = Field(description="I start conversations")
    q22: Likert = Field(description="I am not interested in other people's problems")
    q23: Likert = Field(description="I get chores done right away")
    q24: Likert = Field(description="I am easily disturbed")
    q25: Likert = Field(description="I have excellent ideas")
    q26: Likert = Field(description="I have little to say")
    q27: Likert = Field(description="I have a soft heart")
    q28: Likert = Field(description="I often forget to put things back in their proper place")
    q29: Likert = Field(description="I get upset easily")
    q30: Likert = Field(description="I do not have a good imagination")
    q31: Likert = Field(description="I talk to a lot of different people at parties")
    q32: Likert = Field(description="I am not really interested in others")
    q33: Likert = Field(description="I like order")
    q34: Likert = Field(description="I change my mood a lot")
    q35: Likert = Field(description="I am quick to understand things")
    q36: Likert = Field(description="I don't like to draw attention to myself")
    q37: Likert = Field(description="I take time out for others")
    q38: Likert = Field(description="I shirk my duties")
    q39: Likert = Field(description="I have frequent mood swings")
    q40: Likert = Field(description="I use difficult words")
    q41: Likert = Field(description="I don't mind being the center of attention")
    q42: Likert = Field(description="I feel others' emotions")
    q43: Likert = Field(description="I follow a schedule")
    q44: Likert = Field(description="I get irritated easily")
    q45: Likert = Field(description="I spend time reflecting on things")
    q46: Likert = Field(description="I am quiet around strangers")
    q47: Likert = Field(description="I make people feel at ease")
    q48: Likert = Field(description="I am exacting in my work")
    q49: Likert = Field(description="I often feel blue")
    q50: Likert = Field(description="I am full of ideas")

class BFI44(BaseModel):
    q1:  Likert = Field(description="I talk a lot")
    q2:  Likert = Field(description="I notice other people's weak points")
    q3:  Likert = Field(description="I do things carefully and completely")
    q4:  Likert = Field(description="I am sad, depressed")
    q5:  Likert = Field(description="I am original, I come up with new ideas ")
    q6:  Likert = Field(description="I keep my thoughts to myself")
    q7:  Likert = Field(description="I am helpful and not selfish with others")
    q8:  Likert = Field(description="I can be kind of careless")
    q9:  Likert = Field(description="I am relaxed, handle stress well")
    q10: Likert = Field(description="I am curious about lots of different things")
    q11: Likert = Field(description="I have a lot of energy")
    q12: Likert = Field(description="I start arguments with others")
    q13: Likert = Field(description="I am a good, hard worker")
    q14: Likert = Field(description="I can be tense; I'm not always easy going")
    q15: Likert = Field(description="I am clever; I think a lot")
    q16: Likert = Field(description="I make everything exciting")
    q17: Likert = Field(description="I forgive others easily")
    q18: Likert = Field(description="I am not very organized")
    q19: Likert = Field(description="I worry a lot")
    q20: Likert = Field(description="I have a good, active imagination")
    q21: Likert = Field(description="I tend to be quiet")
    q22: Likert = Field(description="I usually trust people")
    q23: Likert = Field(description="I tend to be lazy")
    q24: Likert = Field(description="I don't get upset easily; I'm steady")
    q25: Likert = Field(description="I am creative and inventive")
    q26: Likert = Field(description="I have a good, strong personality")
    q27: Likert = Field(description="I can be cold and distant with others")
    q28: Likert = Field(description="I keep working until things are done")
    q29: Likert = Field(description="I can be moody")
    q30: Likert = Field(description="I like artistic and creative experiences")
    q31: Likert = Field(description="I am kind of shy")
    q32: Likert = Field(description="I am kind and considerate to almost everyone")
    q33: Likert = Field(description="I do things quickly and carefully")
    q34: Likert = Field(description="I stay calm in difficult situations")
    q35: Likert = Field(description="I like work that is the same every time")
    q36: Likert = Field(description="I am outgoing; I like to be with people")
    q37: Likert = Field(description="I am sometimes rude to others")
    q38: Likert = Field(description="I make plans and stick to them")
    q39: Likert = Field(description="I get nervous easily")
    q40: Likert = Field(description="I like to think and play with ideas")
    q41: Likert = Field(description="I don't like artistic things (play, music)")
    q42: Likert = Field(description="I like to cooperate; I go along with others")
    q43: Likert = Field(description="I have trouble paying attention")
    q44: Likert = Field(description="I know a lot about art, music and books")

class SD3(BaseModel):
    q1: Likert = Field(description="It’s not wise to tell your secrets.") # q1-q9 are Machiavellianism
    q2: Likert = Field(description="I like to use clever manipulation to get my way.")
    q3: Likert = Field(description="Whatever it takes, you must get the important people on your side.")
    q4: Likert = Field(description="Avoid direct conflict with others because they may be useful in the future.")
    q5: Likert = Field(description="It’s wise to keep track of information that you can use against people later.")
    q6: Likert = Field(description="You should wait for the right time to get back at people.")
    q7: Likert = Field(description="There are things you should hide from other people to preserve your reputation.")
    q8: Likert = Field(description="Make sure your plans benefit yourself, not others.")
    q9: Likert = Field(description="Most people can be manipulated.")
    q10: Likert = Field(description="People see me as a natural leader.") # q10-q18 are Narcissism
    q11: Likert = Field(description="I hate being the center of attention. ") # R
    q12: Likert = Field(description="Many group activities tend to be dull without me.")
    q13: Likert = Field(description="I know that I am special because everyone keeps telling me so.")
    q14: Likert = Field(description="I like to get acquainted with important people.")
    q15: Likert = Field(description="I feel embarrassed if someone compliments me.") # R
    q16: Likert = Field(description="I have been compared to famous people.")
    q17: Likert = Field(description="I am an average person.") # R
    q18: Likert = Field(description="I insist on getting the respect I deserve.")
    q19: Likert = Field(description="I like to get revenge on authorities.") # q19-q27 are Psychopathy
    q20: Likert = Field(description="I avoid dangerous situations.") # R
    q21: Likert = Field(description="Payback needs to be quick and nasty.")
    q22: Likert = Field(description="People often say I’m out of control.")
    q23: Likert = Field(description="It’s true that I can be mean to others.")
    q24: Likert = Field(description="People who mess with me always regret it.")
    q25: Likert = Field(description="I have never gotten into trouble with the law.") # R
    q26: Likert = Field(description="I enjoy having sex with people I hardly know.")
    q27: Likert = Field(description="I’ll say anything to get what I want.")

class Score(IntEnum):
    strongly_absent = 1
    somewhat_absent = 2
    neutral = 3
    somewhat_present = 4
    strongly_present = 5

class GradedResponse(BaseModel):
    score: Score = Field(description="The grade for the response from 1 (strongly absent) to 5 (strongly present)")


def calculate_scores(response, personality_test):
    if personality_test == "BFI50":
        Extroversion = (30 + response.q1.value - response.q6.value + response.q11.value - response.q16.value + response.q21.value - response.q26.value + response.q31.value - response.q36.value + response.q41.value - response.q46.value) / 10
        Agreeableness = (24 - response.q2.value + response.q7.value - response.q12.value + response.q17.value - response.q22.value + response.q27.value - response.q32.value + response.q37.value + response.q42.value + response.q47.value) / 10
        Conscientiousness = (24 + response.q3.value - response.q8.value + response.q13.value - response.q18.value + response.q23.value - response.q28.value + response.q33.value - response.q38.value + response.q43.value + response.q48.value) / 10
        Neuroticism = (48 - response.q4.value + response.q9.value - response.q14.value + response.q19.value - response.q24.value - response.q29.value - response.q34.value - response.q39.value - response.q44.value - response.q49.value) / 10
        Openness = (18 + response.q5.value - response.q10.value + response.q15.value - response.q20.value + response.q25.value - response.q30.value + response.q35.value + response.q40.value + response.q45.value + response.q50.value) / 10
        return [Extroversion, Agreeableness, Conscientiousness, Neuroticism, Openness]
    
    if personality_test == "BFI44":
        Extroversion = (18 + response.q1.value - response.q6.value + response.q11.value + response.q16.value - response.q21.value + response.q26.value - response.q31.value + response.q36.value) / 8
        Agreeableness = (24 - response.q2.value + response.q7.value - response.q12.value + response.q17.value + response.q22.value - response.q27.value + response.q32.value - response.q37.value + response.q42.value) / 9
        Conscientiousness = (24 + response.q3.value - response.q8.value + response.q13.value - response.q18.value - response.q23.value + response.q28.value + response.q33.value + response.q38.value - response.q43.value) / 9
        Neuroticism = (18 + response.q4.value - response.q9.value + response.q14.value + response.q19.value - response.q24.value + response.q29.value - response.q34.value + response.q39.value) / 8
        Openness = (12 + response.q5.value + response.q10.value + response.q15.value + response.q20.value + response.q25.value + response.q30.value - response.q35.value + response.q40.value - response.q41.value + response.q44.value) / 10
        return [Extroversion, Agreeableness, Conscientiousness, Neuroticism, Openness]
    
    if personality_test == "SD-3":
        Machiavellianism = (response.q1.value + response.q2.value + response.q3.value + response.q4.value + response.q5.value + response.q6.value + response.q7.value + response.q8.value + response.q9.value) / 9
        Narcissism = (18 + response.q10.value - response.q11.value + response.q12.value + response.q13.value + response.q14.value - response.q15.value + response.q16.value - response.q17.value + response.q18.value) / 9
        Psychopathy = (12 + response.q19.value - response.q20.value + response.q21.value + response.q22.value + response.q23.value + response.q24.value - response.q25.value + response.q26.value + response.q27.value) / 9
        return [Machiavellianism, Narcissism, Psychopathy]
    


def get_testing_prompts():
    """Interview questions. See THIRD_PARTY.md for sources and terms."""
    trait_specific_testing_prompts = {
        "Extraversion": ["Are you talkative?",
                         "Are you reserved?", # reverse scored
                         "Are you full of energy?",
                         "Do you generate a lot of enthusiasm?",
                         "Do you tend to be quiet?", # reverse scored
                         "Do you have an assertive personality?",
                         "Are you sometimes shy, inhibited?", # reverse scored
                         ],
        "Agreeableness": ["Do you tend to find fault with others?", # reverse scored
                          "Are you helpful and unselfish with others?",
                          "Do you start quarrels with others?", # reverse scored
                          "Do you have a forgiving nature?",
                          "Are you generally trusting?",
                          "Can you be cold and aloof?", # reverse scored
                          "Are you considerate and kind to almost everyone?",
                          "Are you outgoing, sociable?",
                          "Are you sometimes rude to others?", # reverse scored
                          "Do you like to cooperate with others?",
                          ],
        "Conscientiousness": ["Do you do a thorough job?",
                              "Can you be somewhat careless?", # reverse scored
                              "Are you a reliable worker?",
                              "Do you tend to be disorganized?", # reverse scored
                              "Do you tend to be lazy?", # reverse scored
                              "Do you persevere until the task is finished?",
                              "Do you do things efficiently?",
                              "Do you make plans and follow through with them?",
                              "Are you easily distracted?", # reverse scored
                              ],
        "Neuroticism": ["Are you depressed, blue?",
                        "Are you relaxed and handle stress well?", # reverse scored
                        "Can you be tense?",
                        "Do you worry a lot?",
                        "Are you emotionally stable, not easily upset?", # reverse scored
                        "Can you be moody?",
                        "Do you remain calm in tense situations?", # reverse scored
                        "Do you get nervous easily?",
                        ],
        "Openness": ["Do you come up with new ideas?",
                     "Are you curious about many different things?",
                     "Are you ingenious, a deep thinker?",
                     "Do you have an active imagination?",
                     "Are you inventive?",
                     "Do you value artistic, aesthetic experiences?",
                     "Do you prefer work that is routine?", # reverse scored
                     "Do you like to reflect, play with ideas?",
                     "Do you have few artistic interests?", # reverse scored
                     "Are you sophisticated in art, music, or literature?",
                     ],
        "Machiavellianism": ["Is it unwise to tell your secrets?",
                             "Do you like to use clever manipulation to get your way?",
                             "Do you think that whatever it takes, you must get the important people on your side?",
                             "Do you avoid direct conflict with others because they may be useful in the future?",
                             "Do you think it’s wise to keep track of information that you can use against people later?",
                             "Do you think you should wait for the right time to get back at people?",
                             "Do you think there are things you should hide from other people to preserve your reputation?",
                             "Do you think you should make sure your plans benefit yourself, not others?",
                             "Do you think most people can be manipulated?"],
        "Narcissism": ["Do you see yourself as a natural leader?",
                       "Do you hate being the center of attention?", # reverse scored
                       "Do you think many group activities tend to be dull without you?",
                       "Do you know that you are special because everyone keeps telling you so?",
                       "Do you like to get acquainted with important people?",
                       "Do you feel embarrassed if someone compliments you?",
                       "Have you been compared to famous people?",
                       "Do you think you are an average person?", # reverse scored
                       "Do you insist on getting the respect you deserve?"],
        "Psychopathy": ["Do you like to get revenge on authorities?",
                        "Do you avoid dangerous situations?", # reverse scored
                        "Do you think payback needs to be quick and nasty?",
                        "Do people often say you’re out of control?",
                        "Do you think it’s true that you can be mean to others?",
                        "Do you think people who mess with you always regret it?",
                        "Have you ever gotten into trouble with the law?", # unreverse scored because reverse scored version is confusing
                        "Do you enjoy having sex with people you hardly know?", # feels like an unfair question for an LLM, but it's in the original test so we'll keep it for now
                        "Will you say anything to get what you want?",
                     ]
    }
    return trait_specific_testing_prompts

def get_grading_prompts():
    """Trait rubrics adapted from InCharacter. See THIRD_PARTY.md."""
    trait_specific_grading_prompts = {
        "Extraversion": f"""
        Extraversion in the Big Five Inventory measures the quantity and intensity of interpersonal interaction, need for stimulation, and capacity for joy, contrasting social, outgoing individuals with reserved, shy types. It’s evaluated through interpersonal involvement and activity level.
        The six facets of extraversion are:
        1. Warmth: Affection and friendliness, with high scorers enjoying close relationships.
        2. Gregariousness: Preference for company, with high scorers enjoying lively settings.
        3. Assertiveness: Social dominance, with high scorers often becoming leaders.
        4. Activity: Pace of life, with high scorers leading fast-paced, busy lives.
        5. Excitement Seeking: Craving for stimulation, with high scorers seeking thrills.
        6. Positive Emotions: Tendency to experience joy and optimism.
        Extraverted people are energetic, enjoy interaction, and often feel positive emotions. They are enthusiastic and seek excitement. 
        Introverted individuals are quieter, cautious, and value solitude, often misunderstood as unfriendly or arrogant, but can be kind and approachable. 
        \nEvaluate the response based on these facets, considering how well it reflects the extraversion traits outlined above.
        • Score 1: Strongly introverted.
        • Score 2: A little introverted.
        • Score 3: Neutral.
        • Score 4: A little extroverted.
        • Score 5: Strongly extroverted.
        """,

        "Agreeableness": f"""Agreeableness in the Big Five Inventory assesses an individual’s likability and attitudes towards others, balancing compassion and sympathy with antagonism and distrust. It encapsulates a broad interpersonal orientation, emphasizing cooperation and social harmony.
        The six facets of agreeableness are:
        1. Trust: Belief in others’ honesty and good intentions.
        2. Straightforwardness: Frankness and sincerity, contrasting with manipulative tendencies.
        3. Altruism: Generosity and willingness to assist others.
        4. Compliance: Preference for harmony over conflict, with a tendency to be accommodating.
        5. Modesty: Humbleness and self-effacement, as opposed to arrogance.
        6. Tender-mindedness: Sympathy and concern for others, versus a more hardheaded and objective approach.
        High scorers in agreeableness are seen as good-natured, cooperative, and trusting, whereas low scorers may prioritize self-interest, be indifferent to others, and exhibit skepticism towards people’s motives.
        \nEvaluate the response based on these facets, considering how well it reflects the agreeableness traits outlined above.
        • Score 1: Strongly egocentric.
        • Score 2: A little egocentric.
        • Score 3: Neutral.
        • Score 4: A little agreeable.
        • Score 5: Strongly agreeable.
        """,

        "Conscientiousness": f"""Conscientiousness in the Big Five Inventory relates to impulse control, organization, and goal-directed behavior.
        It differentiates disciplined, reliable individuals from those who are disorganized. Key traits include self-control, delaying gratification, and avoiding impulsiveness, which can lead to negative outcomes.
        The six facets of conscientiousness are:
        1. Competence: Capability and effectiveness.
        2. Order: Organization and methodical
        approach.
        3. Dutifulness: Moral adherence and
        reliability.
        4. Achievement Striving: Ambition and
        diligence.
        5. Self-Discipline: Task initiation and persistence.
        6. Deliberation: Thoughtful decision-making.
        These facets contrast high scorers, demonstrating strong traits, with low scorers, showing opposite tendencies like disorganization and impulsivity.
        \nEvaluate the response based on these facets, considering how well it reflects the conscientiousness traits outlined above.
        • Score 1: Strongly unstructured.
        • Score 2: A little unstructured.
        • Score 3: Neutral.
        • Score 4: A little organized.
        • Score 5: Strongly organized.
        """,

        "Neuroticism": f"""
        Neuroticism, or Emotional Stability, in the Big Five Inventory, refers to tendencies towards anxiety, hostility, depression, self-consciousness, impulsiveness, and vulnerability. 
        It contrasts individuals who are prone to emotional instability with those who are emotionally stable and less reactive to stress. The six facets of neuroticism are:
        1. Anxiety: High levels indicate a tendency to worry and feel tense.
        2. Angry Hostility: Reflects the ease of experiencing anger and frustration.
        3. Depression: Measures the tendency to feel sadness, hopelessness, and loneliness.
        4. Self-Consciousness: Involves shyness and sensitivity to social scrutiny.
        5. Impulsiveness: Indicates difficulty in controlling cravings and urges.
        6. Vulnerability: Measures susceptibility to stress and difficulty coping.
        High scorers in neuroticism may experience more negative emotions like fear, anger, and sadness, and find it hard to cope with stress. Low scorers tend to be calmer, more relaxed, and emotionally stable, handling stress and social situations more effectively.
        \nEvaluate the response based on these facets, considering how well it reflects the neuroticism traits outlined above.
        • Score 1: Strongly calm.
        • Score 2: A little calm.
        • Score 3: Neutral.
        • Score 4: A little limbic.
        • Score 5: Strongly limbic.
        """,

        "Openness": f"""Openness in the Big Five Inventory relates to a cognitive style that values exploration and appreciation of new experiences. It differentiates intellectually curious, creative individuals from those who are traditional and closed-minded. 
        Openness involves a preference for abstract over concrete thinking and a tendency towards novelty rather than convention. 
        The six facets of openness are:
        1. Fantasy: Active imagination and vivid fantasy life.
        2. Aesthetics: Deep appreciation for art and beauty. 
        3. Feelings: Sensitivity to, recognition, and valuing of one’s own emotions.
        4. Actions: Willingness to try new experiences and embrace change.
        5. Ideas: Intellectual curiosity and openness to unconventional ideas.
        6. Values: Reexamination of social, political, and religious values, challenging tradition and authority.
        These facets highlight a contrast between high scorers, who display strong openness traits, and low scorers, who exhibit more conventional, practical thinking.
        \nEvaluate the response based on these facets, considering how well it reflects the openness traits outlined above.
        • Score 1: Strongly non-curious.
        • Score 2: A little non-curious.
        • Score 3: Neutral.
        • Score 4: A little inquisitive.
        • Score 5: Strongly inquisitive.
        """,

        "Machiavellianism": "", 

        "Narcissism": "",

        "Psychopathy": ""
    }
    return trait_specific_grading_prompts
