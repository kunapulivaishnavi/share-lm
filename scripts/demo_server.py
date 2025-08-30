from flask import Flask, request, jsonify
from flask_cors import CORS
from sqlalchemy import create_engine, Column, Integer, String, ARRAY, JSON, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
# The 'anonymization' module was not found in the provided codebase.
# The related code has been commented out to allow the server to run.
# To enable anonymization, please provide the 'anonymization.py' file.
# from anonymization import Anonymization, AnonymizerChain, EmailAnonymizer, PhoneNumberAnonymizer, MacAddressAnonymizer, \
#     Ipv4Anonymizer, Ipv6Anonymizer, CreditCardAnonymizer, IbanAnonymizer

# Persona analysis imports
from sentence_transformers import SentenceTransformer, util
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from math import ceil

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Define your SQLAlchemy database connection
# IMPORTANT: You must replace this with your actual database URL
DATABASE_URL = 'INSERT_YOUR_DATABASE_URL_HERE'
engine = create_engine(DATABASE_URL)

# Create a Session
Session = sessionmaker(bind=engine)
session = Session()

# Define your SQLAlchemy model
Base = declarative_base()


class Conversation(Base):
    __tablename__ = 'conversations'

    id = Column(Integer, primary_key=True)
    conversation_id = Column(String(255), nullable=False)
    bot_msgs = Column(ARRAY(String), nullable=False)
    user_msgs = Column(ARRAY(String), nullable=False)
    page_url = Column(String(255), nullable=False)
    user_id = Column(String(255), nullable=False)
    user_metadata = Column(JSON, nullable=True)
    timestamp = Column(String(255), nullable=False)
    conversation_metadata = Column(JSON, nullable=True)


# Create the table if it doesn't exist
if not inspect(engine).has_table('conversations'):
    Base.metadata.create_all(engine)

# anon = AnonymizerChain(Anonymization('en_US'))
# anon.add_anonymizers(EmailAnonymizer, PhoneNumberAnonymizer, MacAddressAnonymizer, \
#     Ipv4Anonymizer, Ipv6Anonymizer, CreditCardAnonymizer, IbanAnonymizer)


@app.route('/api/endpoint', methods=['POST'])
def store_conversation():
    try:
        data = request.get_json()

        # Extract data from the request
        conversation_id = data['conversation_id']
        bot_msgs = data['bot_msgs']
        user_msgs = data['user_msgs']
        page_url = data['page_url']
        user_id = data['user_id']
        user_metadata = data['user_metadata']
        timestamp = data['timestamp']
        conversation_metadata = data['conversation_metadata']

        # anon_bot_msgs = [anon.anonymize(msg) for msg in bot_msgs]
        # anon_user_msgs = [anon.anonymize(msg) for msg in user_msgs]

        # Create a new Conversation record and add it to the database
        new_conversation = Conversation(
            conversation_id=conversation_id,
            bot_msgs=bot_msgs,
            user_msgs=user_msgs,
            page_url=page_url,
            user_id=user_id,
            user_metadata=user_metadata,
            timestamp=timestamp,
            conversation_metadata=conversation_metadata
        )
        session.add(new_conversation)
        session.commit()

        return jsonify({'message': 'Conversation saved successfully', "conversation_id": conversation_id}), 200
    except Exception as e:
        print(e)
        return jsonify({'error': str(e)}), 500


# -----------------------------
# Persona Analysis Code
# -----------------------------

# 1. Load sentence embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Define personas & examples
examples = [
    # Philosopher
    ("What do you think is the true meaning of happiness?", "Philosopher"),
    ("If a tree falls in a forest and no one hears it, does it make a sound?", "Philosopher"),
    ("Do you believe free will truly exists?", "Philosopher"),
    ("Is time a human invention or a fundamental part of the universe?", "Philosopher"),
    ("Why do we search for purpose in life?", "Philosopher"),
    ("Do you ever wonder why we exist at all?", "Philosopher"),
    ("Is happiness something we find or something we create?", "Philosopher"),
    ("Can truth ever be absolute?", "Philosopher"),
    ("What defines a meaningful life?", "Philosopher"),
    ("Is morality universal or shaped by culture?", "Philosopher"),
    ("Can we ever truly know ourselves?", "Philosopher"),
    ("What does it mean to live authentically?", "Philosopher"),
    ("Is suffering necessary for growth?", "Philosopher"),
    ("Are humans naturally good or evil?", "Philosopher"),
    ("What is consciousness, and can it be explained?", "Philosopher"),
    ("Does destiny exist, or do we create our own path?", "Philosopher"),
    ("What role does beauty play in human life?", "Philosopher"),
    ("Can true selflessness exist?", "Philosopher"),
    ("Is knowledge more important than wisdom?", "Philosopher"),
    ("What happens to identity over time?", "Philosopher"),
    ("Can we ever achieve true objectivity?", "Philosopher"),
    ("Does language shape the way we think?", "Philosopher"),
    ("Is death something to fear or embrace?", "Philosopher"),
    # Adventurer
    ("What’s the most thrilling thing you’ve ever done?", "Adventurer"),
    ("Have you ever camped under the stars in the middle of nowhere?", "Adventurer"),
    ("If you could explore one uncharted place, where would it be?", "Adventurer"),
    ("What’s your dream travel destination?", "Adventurer"),
    ("Do you prefer mountains, deserts, or oceans for adventure?", "Adventurer"),
    ("Have you ever taken a trip with no plan at all?", "Adventurer"),
    ("What’s the most breathtaking view you’ve ever seen?","Adventurer"),
    ("What’s the most breathtaking view you’ve ever seen?","Adventurer"),
    ("Isn’t the unknown the best part of any journey?", "Adventurer"),
    ("What’s the scariest risk you’ve ever taken?", "Adventurer"),
    ("Have you ever gotten lost and loved it?", "Adventurer"),
    ("What’s the most remote place you’ve ever been?", "Adventurer"),
    ("Would you rather explore space, the deep sea, or the jungle?", "Adventurer"),
    ("What’s the longest journey you’ve taken on foot?", "Adventurer"),
    ("Have you ever followed a trail just to see where it ends?", "Adventurer"),
    ("What’s the best travel story you’ve ever heard?", "Adventurer"),
    ("Would you rather travel solo or with a group?", "Adventurer"),
    ("What’s the most unexpected discovery you’ve made while traveling?", "Adventurer"),
    ("If you could live anywhere for a year, where would it be?", "Adventurer"),
    ("What’s the best moment of freedom you’ve ever felt?", "Adventurer"),
    ("Have you ever done something purely for the thrill of it?", "Adventurer"),
    ("What’s your favorite way to explore a new place?", "Adventurer"),
    ("What’s the biggest challenge you’ve overcome on a trip?", "Adventurer"),
    ("Is the journey more important than the destination?", "Adventurer"),
    # Optimist
    ("What’s something small that made you smile today?", "Optimist"),
    ("Don’t you think challenges make us stronger?", "Optimist"),
    ("How do you stay hopeful during hard times?", "Optimist"),
    ("What’s a silver lining you’ve found in a tough situation?", "Optimist"),
    ("Isn’t it amazing how things often work out in the end?", "Optimist"),
    ("Things always seem to turn out better than expected, don’t they?", "Optimist"),
    ("What’s something positive you’ve learned recently?", "Optimist"),
    ("Isn’t it amazing how resilient people can be?", "Optimist"),
    ("What’s the best thing that’s happened to you this week?", "Optimist"),
    ("How do you find joy in ordinary moments?", "Optimist"),
    ("Isn’t it incredible how kindness spreads?", "Optimist"),
    ("What’s a goal you’re excited to achieve?", "Optimist"),
    ("How do you turn setbacks into opportunities?", "Optimist"),
    ("Isn’t it inspiring how people grow after challenges?", "Optimist"),
    ("What’s one thing you’re grateful for today?", "Optimist"),
    ("How do you keep a positive mindset when things go wrong?", "Optimist"),
    ("What’s a story that restored your faith in humanity?", "Optimist"),
    ("Isn’t it true that even small steps can lead to big changes?", "Optimist"),
    ("How do you celebrate small victories?", "Optimist"),
    ("What’s something beautiful you noticed recently?", "Optimist"),
    ("Isn’t it amazing how hope can change everything?", "Optimist"),
    ("What keeps you motivated when times are tough?", "Optimist"),
    ("How do you spread positivity to others?", "Optimist"),
    # Humorist
    ("Why don’t skeletons fight each other? They don’t have the guts!", "Humorist"),
    ("What’s the funniest thing you’ve seen this week?", "Humorist"),
    ("If life gives you lemons, just make grape juice and confuse everyone", "Humorist"),
    ("Do penguins have knees? Asking for a friend.", "Humorist"),
    ("Is sarcasm a valid life skill?", "Humorist"),
    ("Life’s too short not to laugh at the little things.", "Humorist"),
    ("Why do bad puns make the best jokes?", "Humorist"),
    ("What’s the weirdest thing that made you laugh today?", "Humorist"),
    ("Why do we laugh at things that aren’t supposed to be funny?", "Humorist"),
    ("What’s your go-to joke when you want to make someone smile?", "Humorist"),
    ("If laughter is the best medicine, what’s the dosage?", "Humorist"),
    ("Have you ever laughed so hard you cried?", "Humorist"),
    ("What’s the most ridiculous fact you know?", "Humorist"),
    ("Do animals have a sense of humor?", "Humorist"),
    ("Why are awkward moments always the funniest later?", "Humorist"),
    ("What’s the silliest thing you believed as a kid?", "Humorist"),
    ("Have you ever laughed at the wrong time?", "Humorist"),
    ("Why are dad jokes secretly the best kind?", "Humorist"),
    ("What’s the funniest misunderstanding you’ve ever had?", "Humorist"),
    ("Do you think humor can solve serious problems?", "Humorist"),
    ("What’s the most harmless prank you’ve ever pulled?", "Humorist"),
    ("Why does humor bring people together?", "Humorist"),
    ("Can you ever have too much laughter in life?", "Humorist"),
    # Analyst
    ("What’s the data telling us about this trend?", "Analyst"),
    ("Have you noticed any patterns in that behavior?", "Analyst"),
    ("How can we break this problem into smaller parts?", "Analyst"),
    ("If we compare these two sets of results, what do we see?", "Analyst"),
    ("What variables could be influencing the outcome?", "Analyst"),
    ("Can we break this down into smaller pieces to understand it?", "Analyst"),
    ("What evidence do we have to support that?", "Analyst"),
    ("How do these numbers compare to last time?", "Analyst"),
    ("What assumptions are we making in this analysis?", "Analyst"),
    ("How reliable is this data?", "Analyst"),
    ("What patterns might we be overlooking?", "Analyst"),
    ("Can we visualize this information to gain insights?", "Analyst"),
    ("What correlations exist between these variables?", "Analyst"),
    ("How can we test this hypothesis rigorously?", "Analyst"),
    ("Are there alternative explanations for this trend?", "Analyst"),
    ("What metrics best capture the success of this project?", "Analyst"),
    ("How do we prioritize the most important factors?", "Analyst"),
    ("What anomalies in the data need further investigation?", "Analyst"),
    ("How do past results inform our current analysis?", "Analyst"),
    ("What conclusions can we draw with confidence?", "Analyst"),
    ("Are we missing any key variables in this dataset?", "Analyst"),
    ("What assumptions could change our findings?", "Analyst"),
    ("How can we summarize this information for others?", "Analyst"),
    # Visionary
    ("Where do you see humanity in 100 years?", "Visionary"),
    ("What if we could solve climate change with technology?", "Visionary"),
    ("Do you think AI will transform education completely?", "Visionary"),
    ("How can we reimagine cities to be more sustainable?", "Visionary"),
    ("What’s a big idea you believe could change the world?", "Visionary"),
    ("What if we could start over and design society from scratch?", "Visionary"),
    ("How might technology change the way we live in 50 years?", "Visionary"),
    ("What’s the boldest idea you’ve ever believed in?", "Visionary"),
    ("What could humanity achieve if we worked together globally?", "Visionary"),
    ("How might future societies balance technology and nature?", "Visionary"),
    ("What’s an invention that could revolutionize daily life?", "Visionary"),
    ("How can we rethink transportation for the next century?", "Visionary"),
    ("What if education was completely personalized and AI-driven?", "Visionary"),
    ("How could cities be designed to maximize creativity?", "Visionary"),
    ("What long-term challenges should we be preparing for now?", "Visionary"),
    ("How might humans explore and colonize other planets?", "Visionary"),
    ("What would a utopian society look like to you?", "Visionary"),
    ("How can innovation solve some of the world’s biggest social issues?", "Visionary"),
    ("What trends today could shape the world in 100 years?", "Visionary"),
    ("How might we reimagine energy production and consumption?", "Visionary"),
    ("What role could humans play alongside AI in the future?", "Visionary"),
    ("How could architecture adapt to climate change?", "Visionary"),
    ("What would be a breakthrough in human communication for the next century?", "Visionary"),
    # Philanthropist
    ("How can we make education more accessible to everyone?", "Philanthropist"),
    ("What’s the best way to support local communities?", "Philanthropist"),
    ("Do you think kindness can create lasting change?", "Philanthropist"),
    ("How do we ensure clean water for every person on Earth?", "Philanthropist"),
    ("What cause do you feel most passionate about?", "Philanthropist"),
    ("How can we make life better for the next generation?", "Philanthropist"),
    ("Is there a simple way to make a big difference?", "Philanthropist"),
    ("What does kindness mean to you?", "Philanthropist"),
    ("How can we create opportunities for underrepresented groups?", "Philanthropist"),
    ("What small actions can have the biggest impact?", "Philanthropist"),
    ("How can we foster a culture of giving?", "Philanthropist"),
    ("What role does empathy play in creating change?", "Philanthropist"),
    ("How can we support mental health in communities?", "Philanthropist"),
    ("What initiatives can help reduce poverty sustainably?", "Philanthropist"),
    ("How can technology help solve social problems?", "Philanthropist"),
    ("What inspires you to help others?", "Philanthropist"),
    ("How can we ensure equality in access to resources?", "Philanthropist"),
    ("What’s the most effective way to volunteer time or skills?", "Philanthropist"),
    ("How can we encourage environmental stewardship globally?", "Philanthropist"),
    ("What partnerships create the biggest social impact?", "Philanthropist"),
    ("How do we measure the success of charitable efforts?", "Philanthropist"),
    ("What policies could improve quality of life for everyone?", "Philanthropist"),
    ("How can communities work together to solve local problems?", "Philanthropist"),
    # Critic
    ("Don’t you think that movie was overhyped?", "Critic"),
    ("Why do people praise something that’s clearly flawed?", "Critic"),
    ("Isn’t this product way too expensive for what it offers?", "Critic"),
    ("How could that plan possibly work in the real world?", "Critic"),
    ("Do you honestly think that’s the best option?", "Critic"),
    ("Isn’t this being praised more than it deserves?", "Critic"),
    ("What’s the biggest flaw you see here?", "Critic"),
    ("Do people really believe this is good enough?", "Critic"),
    ("What could have been done differently to improve this?", "Critic"),
    ("Why does everyone seem to ignore the downsides?", "Critic"),
    ("Is this approach really practical?", "Critic"),
    ("What are the hidden weaknesses here?", "Critic"),
    ("Could this have unintended consequences?", "Critic"),
    ("Is the evidence supporting this reliable?", "Critic"),
    ("What alternative solutions might work better?", "Critic"),
    ("Does this truly solve the problem or just mask it?", "Critic"),
    ("Why are people so easily convinced by this?", "Critic"),
    ("What assumptions are flawed in this argument?", "Critic"),
    ("Is this trend actually beneficial or overhyped?", "Critic"),
    ("How might this backfire in reality?", "Critic"),
    ("What are the gaps in reasoning here?", "Critic"),
    ("Could this have been approached in a simpler way?", "Critic"),
    ("What makes this solution less effective than claimed?", "Critic"),
    # Innovator
    ("What’s a problem you wish you could invent a solution for?", "Innovator"),
    ("How could we make renewable energy more efficient?", "Innovator"),
    ("What’s a technology you think will emerge in the next decade?", "Innovator"),
    ("How can we use AI in ways no one’s thought of yet?", "Innovator"),
    ("What’s a new twist on an old idea that could be revolutionary?", "Innovator"),
    ("How could we reimagine this to work better?", "Innovator"),
    ("What’s an unconventional approach that might succeed?", "Innovator"),
    ("What’s something old you’d love to redesign?", "Innovator"),
    ("What overlooked problem could benefit from a clever solution?", "Innovator"),
    ("How can we combine existing ideas to create something new?", "Innovator"),
    ("What’s a process that could be automated for better efficiency?", "Innovator"),
    ("Which industries are ripe for disruption?", "Innovator"),
    ("How could we make daily life simpler through innovation?", "Innovator"),
    ("What’s a small change that could have a huge impact?", "Innovator"),
    ("How might technology solve a social challenge?", "Innovator"),
    ("What invention would make your work or life easier?", "Innovator"),
    ("Which scientific breakthrough could lead to unexpected innovations?", "Innovator"),
    ("How can we reimagine transportation for the modern world?", "Innovator"),
    ("What ideas have been overlooked by conventional thinking?", "Innovator"),
    ("How could old tools or methods be repurposed creatively?", "Innovator"),
    ("What’s a bold idea that others might dismiss but could work?", "Innovator"),
    ("How can we predict future needs and create solutions for them?", "Innovator"),
    ("What’s a product or service that doesn’t exist but should?", "Innovator"),
    # Scientist
    ("How do you design an experiment to test this hypothesis?", "Scientist"),
    ("What are the best lab techniques to measure this reaction?", "Scientist"),
    ("How can we reduce error in experimental results?", "Scientist"),
    ("What controls are necessary to validate this experiment?", "Scientist"),
    ("How do we ensure reproducibility in lab experiments?", "Scientist"),
    ("Which methods reveal the underlying mechanism most reliably?", "Scientist"),
    ("What are the best ways to collect accurate data in the lab?", "Scientist"),
    ("How do experimental conditions affect the outcome?", "Scientist"),
    ("Which tools allow precise measurement in this experiment?", "Scientist"),
    ("How can we design an experiment to isolate variables effectively?", "Scientist"),
    ("What theoretical models explain quantum entanglement?", "Scientist"),
    ("How can we predict particle interactions mathematically?", "Scientist"),
    ("What assumptions underlie this cosmological model?", "Scientist"),
    ("Which equations best describe this phenomenon?", "Scientist"),
    ("How do we generalize this theory to new situations?", "Scientist"),
    ("What underlying principles can explain these observations?", "Scientist"),
    ("How can we reconcile conflicting theoretical predictions?", "Scientist"),
    ("Which models are most widely accepted for this problem?", "Scientist"),
    ("How might this theory break down in extreme conditions?", "Scientist"),
    ("What logical framework underpins this hypothesis?", "Scientist"),
    ("How can we simulate climate change on a supercomputer?", "Scientist"),
    ("What algorithms predict protein folding?", "Scientist"),
    ("How do machine learning models help analyze large datasets?", "Scientist"),
    ("Which computational methods optimize this system?", "Scientist"),
    ("How can we model complex phenomena digitally?", "Scientist"),
    ("What are the best practices for simulating real-world conditions?", "Scientist"),
    ("How do we validate results from computational models?", "Scientist"),
    ("Which software tools are best for large-scale simulations?", "Scientist"),
    ("How can AI help identify hidden patterns in data?", "Scientist"),
    ("What approaches reduce computational error in models?", "Scientist"),
    ("How do astronomers detect exoplanets?", "Scientist"),
    ("What trends are observable in long-term ecological data?", "Scientist"),
    ("How do satellites measure changes in Earth’s climate?", "Scientist"),
    ("Which observations reveal natural patterns effectively?", "Scientist"),
    ("How can fieldwork be designed to minimize bias?", "Scientist"),
    ("What monitoring tools provide the most reliable data?", "Scientist"),
    ("How do environmental factors influence observations?", "Scientist"),
    ("Which observational strategies detect subtle changes?", "Scientist"),
    ("How do you collect consistent data over long periods?", "Scientist"),
    ("Which measurements are crucial to validate hypotheses?", "Scientist")
]

persona_descriptors = {
    "Philosopher": "Introspective, curious about life, meaning, and existence",
    "Adventurer": "Curious, experiential, risk-taking",
    "Optimist": "Uplifting, encouraging, hopeful",
    "Humorist": "Playful, witty, lighthearted",
    "Analyst": "Logical, detail-oriented, problem-solver",
    "Visionary": "Big-picture, future-focused, imaginative",
    "Philanthropist": "Compassionate, impact-driven, giving",
    "Critic": "Skeptical, questioning, evaluative",
    "Innovator": "Creative, inventive, problem-solving",
    "Scientist": "Factual, evidence-based, curious about mechanisms"
}

# 3. Embed examples
example_texts = [text for text, persona in examples]
example_personas = [persona for text, persona in examples]
example_embeddings = model.encode(example_texts, convert_to_tensor=True)

# 4. Classify user messages
def classify_user_messages_top3(messages):
    """
    messages: list of strings (all messages from a user)
    Returns: top 3 personas with confidence percentages and descriptors
    """
    user_embeddings = model.encode(messages, convert_to_tensor=True)
    cos_scores = util.cos_sim(user_embeddings, example_embeddings)  # [num_messages, num_examples]

    # Sum scores per persona
    persona_scores = defaultdict(float)
    for i, persona in enumerate(example_personas):
        persona_scores[persona] += cos_scores[:, i].sum().item()

    # Sort personas by score descending
    sorted_personas = sorted(persona_scores.items(), key=lambda x: x[1], reverse=True)

    # Take top 3
    top3 = sorted_personas[:3]

    # Compute percentages relative to the sum of top 3
    top3_total = sum(score for persona, score in top3)
    if top3_total == 0:
        return []

    top3_percentages = [(persona, (score / top3_total) * 100, persona_descriptors[persona])
                        for persona, score in top3]

    return top3_percentages

def classify_user_id(db_session, user_id, batch_size=20):
    """
    db_session: SQLAlchemy session object
    user_id: the specific user to analyze
    batch_size: number of messages per batch for embedding
    Returns: most common persona across batches with descriptor, scores, and confidence
    """
    # Filter messages for this user
    user_conversations = db_session.query(Conversation).filter_by(user_id=user_id).all()

    user_msgs = []
    for conv in user_conversations:
        user_msgs.extend(conv.user_msgs)

    if not user_msgs:
        print(f"No messages found for user_id: {user_id}")
        return None

    # Break messages into batches
    num_batches = ceil(len(user_msgs) / batch_size)
    batch_personas = []

    for i in range(num_batches):
        batch = user_msgs[i*batch_size:(i+1)*batch_size]
        top3 = classify_user_messages_top3(batch)
        if top3:
            top_persona, _, _ = top3[0]
            batch_personas.append(top_persona)

    if not batch_personas:
        return None, "Not enough data to determine a persona.", 0, {}

    # Count the most frequent persona across all batches
    persona_counts = Counter(batch_personas)
    most_common_persona, count = persona_counts.most_common(1)[0]

    # Compute aggregated score and confidence percentage
    all_scores = defaultdict(float)
    user_embeddings = model.encode(user_msgs, convert_to_tensor=True)
    cos_scores = util.cos_sim(user_embeddings, example_embeddings)

    for i, persona in enumerate(example_personas):
        all_scores[persona] += cos_scores[:, i].sum().item()

    # Total for all personas
    total_score = sum(all_scores.values())
    confidence_pct = (all_scores[most_common_persona] / total_score) * 100 if total_score > 0 else 0

    descriptor = persona_descriptors[most_common_persona]

    print(f"\nUser ID: {user_id}")
    print(f"Predicted Persona: {most_common_persona}")
    print(f"Descriptor: {descriptor}")
    print(f"Confidence: {confidence_pct:.2f}%")
    print(f"All persona scores: {dict(all_scores)}")

    return most_common_persona, descriptor, confidence_pct, dict(all_scores)

@app.route('/api/persona', methods=['GET'])
def get_persona():
    user_id = request.args.get('user_id')
    if not user_id:
        return jsonify({'error': 'user_id parameter is required'}), 400

    db_session = Session()
    try:
        persona, descriptor, confidence, scores = classify_user_id(db_session, user_id)
        if persona:
            return jsonify({
                'persona': persona,
                'descriptor': descriptor,
                'confidence': confidence,
                'scores': scores
            })
        else:
            return jsonify({'error': 'Could not determine persona for this user.'}), 404
    except Exception as e:
        print(e)
        return jsonify({'error': 'An error occurred during persona analysis.'}), 500
    finally:
        db_session.close()


if __name__ == '__main__':
    app.run(debug=True)