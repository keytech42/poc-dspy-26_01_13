"""
Challenging Datasets for DSPy Optimization
==========================================

This module provides various challenging datasets that demonstrate
DSPy's prompt optimization capabilities. Each dataset is designed to:

1. Require multi-step reasoning that trips up weaker models
2. Include distractors, negation, and counter-intuitive answers
3. Have baseline accuracy well below 100% on smaller LLMs
4. Show measurable improvement after optimization

Available Datasets:
- Multi-hop Reasoning: Deep chains with distractors and negation
- Complex Math Word Problems: Multi-step with unit traps and edge cases
- Contextual Sentiment Analysis: Sarcasm, irony, double negatives, cultural nuance
- Reading Comprehension: Implicit inference from dense, misleading passages
"""

from typing import Literal

import dspy


# =============================================================================
# Multi-Hop Reasoning Dataset
# =============================================================================
def get_multihop_reasoning_dataset() -> tuple[list[dspy.Example], list[dspy.Example]]:
    """
    Multi-hop reasoning with deep chains, distractors, negation,
    and counter-intuitive setups that require careful tracking.

    Expected baseline accuracy (Claude 3 Haiku): ~30-50%
    Expected optimized accuracy: ~55-75%
    """

    data = [
        # --- Deep transitive chains with distractors ---
        {
            "context": (
                "Alice is taller than Bob. Carol is shorter than Dave. "
                "Bob is taller than Carol. Dave is shorter than Alice. "
                "Eve is taller than Alice."
            ),
            "question": "Who is the third tallest?",
            "answer": "Dave",
        },
        {
            "context": (
                "Box A weighs more than Box B. Box C weighs less than Box D. "
                "Box B weighs more than Box D. Box E weighs less than Box C. "
                "Box F weighs more than Box A but less than Box G."
            ),
            "question": "Which box is the lightest?",
            "answer": "Box E",
        },
        {
            "context": (
                "Train X is faster than Train Y. Train Z is slower than Train W. "
                "Train Y is faster than Train W. Train V is faster than Train X "
                "but slower than Train U."
            ),
            "question": "Rank all trains from fastest to slowest.",
            "answer": "U, V, X, Y, W, Z",
        },
        # --- Negation chains ---
        {
            "context": (
                "None of the managers approved the proposal. "
                "The CEO is not a manager. The board said they would approve "
                "whatever the CEO does not reject. The CEO rejected the proposal."
            ),
            "question": "Did the board approve the proposal?",
            "answer": "No",
        },
        {
            "context": (
                "All students who did not fail the exam are eligible for the scholarship. "
                "Students who scored below 60 failed. Tom scored 59. "
                "Maria did not score below 60. Jake scored exactly 60."
            ),
            "question": "Which of Tom, Maria, and Jake are eligible for the scholarship?",
            "answer": "Maria and Jake",
        },
        {
            "context": (
                "No one who is not a member can enter the club. "
                "All employees are members. Contractors are not employees. "
                "Sam is a contractor. Lisa is an employee. "
                "However, contractors who have a guest pass can also enter."
            ),
            "question": "Can Sam enter the club without a guest pass?",
            "answer": "No",
        },
        # --- Temporal reasoning with conflicts ---
        {
            "context": (
                "The meeting was moved from 3 PM to 4 PM. "
                "The preparation takes 45 minutes and must end when the meeting starts. "
                "Lunch is from 12 PM to 1 PM. Travel to the meeting room takes 15 minutes. "
                "You need to leave your desk before preparation starts to travel to the meeting room."
            ),
            "question": "What is the latest time you can leave your desk?",
            "answer": "3:00 PM",
        },
        {
            "context": (
                "A bus departs every 25 minutes starting at 6:00 AM. "
                "The walk to the bus stop takes 12 minutes. "
                "You need to arrive at your destination by 8:00 AM. "
                "The bus ride is 35 minutes. "
                "You woke up at 6:50 AM."
            ),
            "question": "Will you make it to your destination by 8:00 AM?",
            "answer": "No",
        },
        {
            "context": (
                "Project Alpha starts on Monday and takes 4 working days. "
                "Project Beta cannot start until Alpha is complete and takes 3 working days. "
                "Project Gamma takes 2 working days and can run in parallel with Alpha. "
                "Project Delta depends on both Beta and Gamma being complete and takes 1 working day. "
                "Weekends (Saturday and Sunday) are not working days."
            ),
            "question": "If Alpha starts on a Monday, on what day of the week does Delta finish?",
            "answer": "Wednesday",
        },
        # --- Spatial reasoning with misdirection ---
        {
            "context": (
                "The library is 3 blocks east of the park. "
                "The school is 2 blocks north of the library. "
                "The hospital is 3 blocks west of the school. "
                "The cafe is 2 blocks south of the hospital."
            ),
            "question": "How far is the cafe from the park, and in what direction?",
            "answer": "2 blocks north",
        },
        {
            "context": (
                "Room 1 is directly above Room 2. Room 3 is to the right of Room 1. "
                "Room 4 is directly below Room 3. Room 5 is to the left of Room 4. "
                "Room 6 is directly above Room 5."
            ),
            "question": "Are Room 6 and Room 1 the same room or different rooms?",
            "answer": "Same room",
        },
        # --- Conditional / logical puzzles ---
        {
            "context": (
                "If it is raining, the outdoor event is cancelled. "
                "If the outdoor event is cancelled, people go to the indoor venue. "
                "If people go to the indoor venue, the parking lot fills up. "
                "If the parking lot fills up, latecomers must park on the street. "
                "It is raining."
            ),
            "question": "Where do latecomers park?",
            "answer": "On the street",
        },
        {
            "context": (
                "A store has a policy: buy 2 get 1 free on all items. "
                "The discount applies to the cheapest item. "
                "Alice buys items costing $10, $15, and $8. "
                "Bob buys items costing $20 and $20. "
                "Carol buys items costing $5, $5, $5, $5, $5, and $5."
            ),
            "question": "How much does Carol pay in total?",
            "answer": "$20",
        },
        {
            "context": (
                "In a tournament, each team plays every other team exactly once. "
                "A win gives 3 points, a draw gives 1 point, and a loss gives 0 points. "
                "There are 4 teams: A, B, C, D. "
                "A beat B and C but lost to D. "
                "B beat C and D. "
                "C lost to everyone. "
                "D beat A but lost to B and C."
            ),
            "question": "Wait — there's a contradiction. Which result is contradictory?",
            "answer": "D lost to C but C lost to everyone",
        },
        # --- Family / relationship chains ---
        {
            "context": (
                "Anna is Ben's mother. Ben is Carol's brother. "
                "Carol married Dan. Dan's father is Edward. "
                "Edward has a wife named Fiona. "
                "Carol and Dan have a daughter named Grace."
            ),
            "question": "What is Anna's relationship to Grace?",
            "answer": "Grandmother",
        },
        {
            "context": (
                "Tom is the only child of his parents. "
                "Tom has a son named Jack. Jack has a daughter named Lily. "
                "Lily's mother is named Sarah. Sarah's father is named Robert. "
                "Robert has no relation to Tom by blood."
            ),
            "question": "What is Robert's relationship to Jack?",
            "answer": "Father-in-law",
        },
        # --- Counting and set logic ---
        {
            "context": (
                "In a class of 30 students: 18 study math, 15 study science, "
                "and 10 study both math and science. "
                "Every student studies at least one of the two subjects."
            ),
            "question": "Is this scenario possible? If not, why?",
            "answer": "No, because 18 + 15 - 10 = 23, but the class has 30 students, so 7 students study neither",
        },
        {
            "context": (
                "A group has 5 people. Each person shakes hands with exactly 3 others. "
                "No two people shake hands more than once."
            ),
            "question": "Is this possible?",
            "answer": "No",
        },
        # --- Multi-step deduction ---
        {
            "context": (
                "There are three houses in a row: red, blue, and green (not necessarily in that order). "
                "The cat lives in the house immediately to the left of the blue house. "
                "The dog does not live in the red house. "
                "The green house is on the far right."
            ),
            "question": "In which house does the cat live?",
            "answer": "Red house",
        },
        {
            "context": (
                "Five people (A, B, C, D, E) are sitting in a row. "
                "A is not next to B. B is next to C. C is in the middle. "
                "D is at one end. E is next to A."
            ),
            "question": "What is the order from left to right? (Give one valid arrangement)",
            "answer": "D, B, C, E, A",
        },
        # --- Resource allocation ---
        {
            "context": (
                "A farmer has 100 meters of fencing. "
                "He wants to make a rectangular pen against a barn wall "
                "(so he only needs fencing on 3 sides). "
                "He wants to maximize the area."
            ),
            "question": "What are the dimensions of the pen for maximum area?",
            "answer": "25 meters by 50 meters",
        },
        # --- Probability reasoning ---
        {
            "context": (
                "A bag has 3 red balls and 2 blue balls. "
                "You draw two balls without replacement."
            ),
            "question": "What is the probability that both balls are red? Express as a fraction.",
            "answer": "3/10",
        },
        {
            "context": (
                "A test for a disease is 95% accurate (both sensitivity and specificity). "
                "The disease affects 1 in 1000 people."
            ),
            "question": "If you test positive, what is the approximate probability you actually have the disease?",
            "answer": "About 2%",
        },
        # --- Tricky wording ---
        {
            "context": (
                "A snail climbs a 30-foot well. Each day it climbs 3 feet, "
                "but each night it slips back 2 feet."
            ),
            "question": "How many days does it take to escape the well?",
            "answer": "28",
        },
        {
            "context": (
                "You have two ropes. Each rope takes exactly 60 minutes to burn "
                "from one end to the other, but they burn unevenly — "
                "so half the rope doesn't necessarily take 30 minutes."
            ),
            "question": "How can you measure exactly 45 minutes using these two ropes?",
            "answer": "Light rope 1 from both ends and rope 2 from one end simultaneously. When rope 1 burns out (30 min), light the other end of rope 2. When rope 2 burns out, 45 minutes have passed.",
        },
    ]

    examples = [
        dspy.Example(
            context=d["context"], question=d["question"], answer=d["answer"]
        ).with_inputs("context", "question")
        for d in data
    ]

    split_idx = int(len(examples) * 0.7)
    trainset = examples[:split_idx]
    devset = examples[split_idx:]

    return trainset, devset


# =============================================================================
# Math Word Problems Dataset
# =============================================================================
def get_math_word_problems_dataset() -> tuple[list[dspy.Example], list[dspy.Example]]:
    """
    Multi-step math word problems with unit conversions, tricky wording,
    percentage traps, and edge cases.

    Expected baseline accuracy (Claude 3 Haiku): ~25-45%
    Expected optimized accuracy: ~50-70%
    """

    data = [
        # --- Percentage traps ---
        {
            "question": (
                "A shirt originally costs $80. It is marked down by 25%. "
                "Later, the sale price is marked up by 25%. "
                "What is the final price?"
            ),
            "answer": "75",
        },
        {
            "question": (
                "A store raises prices by 20%, then offers a 20% discount. "
                "Is the final price the same as the original? If not, "
                "what percentage of the original price is the final price?"
            ),
            "answer": "96%",
        },
        {
            "question": (
                "A population grows by 10% in year 1, declines by 10% in year 2, "
                "grows by 10% in year 3, and declines by 10% in year 4. "
                "If the initial population is 10000, what is the final population?"
            ),
            "answer": "9801",
        },
        # --- Unit conversion traps ---
        {
            "question": (
                "A car travels at 90 km/h for 40 minutes, then at 60 km/h for 30 minutes. "
                "What is the total distance in kilometers?"
            ),
            "answer": "90",
        },
        {
            "question": (
                "A recipe requires 2.5 cups of flour for 12 cookies. "
                "You want to make 30 cookies but you only have a tablespoon measure. "
                "There are 16 tablespoons in a cup. "
                "How many tablespoons of flour do you need?"
            ),
            "answer": "100",
        },
        {
            "question": (
                "A water tank fills at 3 liters per minute and drains at 500 milliliters per minute. "
                "If the tank holds 150 liters and starts empty, "
                "how many minutes until it is full?"
            ),
            "answer": "60",
        },
        # --- Multi-step with dependencies ---
        {
            "question": (
                "Alice, Bob, and Carol split a dinner bill. The food costs $84, "
                "tax is 8.5%, and they want to tip 20% on the pre-tax amount. "
                "They split everything equally. How much does each person pay? "
                "Round to the nearest cent."
            ),
            "answer": "35.98",
        },
        {
            "question": (
                "A company has 120 employees. 40% work in engineering, "
                "30% work in sales, and the rest work in operations. "
                "The company lays off 25% of engineering, 10% of sales, "
                "and hires 8 new operations staff. "
                "How many total employees remain?"
            ),
            "answer": "113",
        },
        {
            "question": (
                "Train A leaves City X at 9:00 AM heading east at 80 km/h. "
                "Train B leaves City Y (which is 300 km east of City X) at 10:00 AM heading west at 120 km/h. "
                "At what time do they meet?"
            ),
            "answer": "11:06 AM",
        },
        # --- Compound interest / growth ---
        {
            "question": (
                "You invest $1000 at 5% annual interest compounded yearly. "
                "After 3 years, you withdraw half the total. "
                "How much remains in the account after the withdrawal? "
                "Round to the nearest cent."
            ),
            "answer": "578.81",
        },
        # --- Rate / work problems ---
        {
            "question": (
                "Pipe A fills a pool in 6 hours. Pipe B fills it in 4 hours. "
                "Pipe C drains the pool in 12 hours. "
                "If all three are opened simultaneously, "
                "how many hours does it take to fill the pool?"
            ),
            "answer": "3",
        },
        {
            "question": (
                "Worker A can complete a job in 10 days. Worker B can do it in 15 days. "
                "They work together for 4 days, then B leaves. "
                "How many more days does A need to finish the remaining work?"
            ),
            "answer": "3.33",
        },
        # --- Geometry with reasoning ---
        {
            "question": (
                "A circular pizza has a diameter of 16 inches. "
                "You cut it into 8 equal slices. "
                "What is the area of each slice in square inches? "
                "Use pi = 3.14159 and round to 2 decimal places."
            ),
            "answer": "25.13",
        },
        {
            "question": (
                "A ladder leans against a wall. The foot of the ladder is 6 feet "
                "from the wall, and the ladder reaches 8 feet up the wall. "
                "How long is the ladder?"
            ),
            "answer": "10",
        },
        # --- Combinatorics ---
        {
            "question": (
                "A committee of 3 people must be chosen from 4 men and 3 women. "
                "The committee must have at least 1 woman. "
                "How many different committees are possible?"
            ),
            "answer": "31",
        },
        {
            "question": (
                "How many 3-digit numbers have all digits strictly increasing "
                "(e.g., 123, 248, 369 but not 122 or 321)?"
            ),
            "answer": "84",
        },
        # --- Logic / algebra ---
        {
            "question": (
                "The sum of three consecutive odd numbers is 75. "
                "What is the largest of the three?"
            ),
            "answer": "27",
        },
        {
            "question": (
                "A number when divided by 7 gives a remainder of 3. "
                "When divided by 5, it gives a remainder of 2. "
                "What is the smallest positive number satisfying both conditions?"
            ),
            "answer": "17",
        },
        # --- Tricky wording ---
        {
            "question": (
                "If 5 machines take 5 minutes to make 5 widgets, "
                "how many minutes would it take 100 machines to make 100 widgets?"
            ),
            "answer": "5",
        },
        {
            "question": (
                "A bat and a ball cost $1.10 in total. "
                "The bat costs $1.00 more than the ball. "
                "How much does the ball cost in cents?"
            ),
            "answer": "5",
        },
        {
            "question": (
                "You have a 3-liter jug and a 5-liter jug. "
                "How do you measure exactly 4 liters? "
                "State the minimum number of pour/fill/empty steps needed."
            ),
            "answer": "6",
        },
        # --- Average / weighted problems ---
        {
            "question": (
                "A student's grade is based on: homework 20%, midterm 30%, final 50%. "
                "They scored 95 on homework, 78 on the midterm, and need at least 85 overall. "
                "What is the minimum score they need on the final? "
                "Round up to the nearest whole number."
            ),
            "answer": "84",
        },
        {
            "question": (
                "The average of 5 numbers is 20. When a 6th number is added, "
                "the average becomes 25. What is the 6th number?"
            ),
            "answer": "50",
        },
        # --- Profit / loss ---
        {
            "question": (
                "A merchant buys 50 items at $12 each. "
                "He sells 35 items at $18 each and the remaining items at $8 each. "
                "What is his total profit or loss? State as profit or loss with the amount."
            ),
            "answer": "Profit of $150",
        },
        {
            "question": (
                "An item is sold at a 20% loss for $480. "
                "What was the original cost price?"
            ),
            "answer": "600",
        },
    ]

    examples = [
        dspy.Example(question=d["question"], answer=d["answer"]).with_inputs("question")
        for d in data
    ]

    split_idx = int(len(examples) * 0.7)
    trainset = examples[:split_idx]
    devset = examples[split_idx:]

    return trainset, devset


# =============================================================================
# Contextual Sentiment Analysis Dataset
# =============================================================================
def get_sentiment_analysis_dataset() -> tuple[list[dspy.Example], list[dspy.Example]]:
    """
    Sentiment analysis with heavy sarcasm, irony, double negatives,
    cultural context, and contradictory signals.

    Labels: Positive, Negative, Mixed, Neutral

    Expected baseline accuracy (Claude 3 Haiku): ~35-55%
    Expected optimized accuracy: ~60-80%
    """

    data = [
        # --- Heavy sarcasm ---
        {
            "text": "Oh wonderful, my flight is delayed for the third time today. What an absolutely stellar airline.",
            "answer": "Negative",
        },
        {
            "text": "Sure, I just love working weekends while my friends are at the beach. Living the dream.",
            "answer": "Negative",
        },
        {
            "text": "Wow, another meeting that could have been an email. How productive.",
            "answer": "Negative",
        },
        {
            "text": "Thanks for the 'constructive feedback' that was basically just a list of everything I've ever done wrong. Really helpful.",
            "answer": "Negative",
        },
        # --- Genuine positive that sounds sarcastic ---
        {
            "text": "I honestly can't believe how good this restaurant is. No seriously, I thought it would be mediocre but it blew me away.",
            "answer": "Positive",
        },
        {
            "text": "They said the rollercoaster would be terrifying and they were right — I absolutely loved every second of it.",
            "answer": "Positive",
        },
        # --- Double negatives ---
        {
            "text": "I can't say I wasn't impressed by the performance. It wasn't not entertaining.",
            "answer": "Positive",
        },
        {
            "text": "It's not that the food wasn't bad, it's just that the service wasn't any better.",
            "answer": "Negative",
        },
        {
            "text": "I wouldn't say I didn't not enjoy the movie. But I probably wouldn't watch it again.",
            "answer": "Negative",
        },
        # --- Mixed with complex signals ---
        {
            "text": "The camera on this phone is absolutely incredible — best photos I've ever taken. Battery dies by 2 PM though, so I carry a power bank everywhere.",
            "answer": "Mixed",
        },
        {
            "text": "My new apartment has stunning views of the city skyline, but the walls are so thin I can hear my neighbor's alarm clock. And their arguments. And their cat.",
            "answer": "Mixed",
        },
        {
            "text": "The surgeon saved my mother's life, for which I'm eternally grateful. But the hospital billing department is a nightmare from which I may never wake.",
            "answer": "Mixed",
        },
        {
            "text": "Incredible storyline, phenomenal acting, beautiful cinematography — and the worst ending I've ever seen in a film. Ruined the whole thing.",
            "answer": "Negative",
        },
        # --- Backhanded compliments ---
        {
            "text": "For someone who just started cooking last month, this is actually not terrible.",
            "answer": "Positive",
        },
        {
            "text": "You're so much more articulate than you look.",
            "answer": "Negative",
        },
        {
            "text": "This is the best work you've produced, which honestly isn't saying much given your track record.",
            "answer": "Negative",
        },
        # --- Emotional complexity ---
        {
            "text": "I just finished chemotherapy. I'm exhausted, I'm broke, I lost my hair, but the scans came back clean. I'm going to live.",
            "answer": "Positive",
        },
        {
            "text": "We had to put our dog down today. She was 16 years old and had the best life we could give her. I'm grateful for every moment.",
            "answer": "Mixed",
        },
        {
            "text": "I got the promotion I worked five years for. I should be happy but all I can think about is that my dad isn't here to see it.",
            "answer": "Mixed",
        },
        # --- Neutral disguised as emotional ---
        {
            "text": "The new traffic pattern on Main Street reroutes northbound traffic through Oak Avenue during peak hours from 7-9 AM.",
            "answer": "Neutral",
        },
        {
            "text": "The software update changes the default font from Arial to Helvetica and moves the settings menu to the left sidebar.",
            "answer": "Neutral",
        },
        # --- Cultural / contextual ---
        {
            "text": "My mother-in-law is visiting for the ENTIRE month of December. She's already rearranged my kitchen. Twice.",
            "answer": "Negative",
        },
        {
            "text": "My teenager just voluntarily cleaned their room without being asked. I should check if they're feeling okay.",
            "answer": "Positive",
        },
        # --- Understatement ---
        {
            "text": "Winning the Nobel Prize was a reasonably pleasant experience, I suppose.",
            "answer": "Positive",
        },
        {
            "text": "The house burning down was a minor inconvenience in an otherwise uneventful Tuesday.",
            "answer": "Negative",
        },
    ]

    examples = [
        dspy.Example(text=d["text"], answer=d["answer"]).with_inputs("text")
        for d in data
    ]

    split_idx = int(len(examples) * 0.7)
    trainset = examples[:split_idx]
    devset = examples[split_idx:]

    return trainset, devset


# =============================================================================
# Reading Comprehension Dataset
# =============================================================================
def get_reading_comprehension_dataset() -> tuple[
    list[dspy.Example], list[dspy.Example]
]:
    """
    Reading comprehension requiring deep inference, tracking multiple entities,
    understanding unreliable narrators, and extracting implicit information
    from dense passages with red herrings.

    Expected baseline accuracy (Claude 3 Haiku): ~30-50%
    Expected optimized accuracy: ~55-75%
    """

    data = [
        # --- Implicit causation chains ---
        {
            "passage": (
                "The factory had been producing 1000 units daily until the new environmental "
                "regulations took effect last March. The company invested $2M in new filtration "
                "systems. During the installation, which took three months, only two of the five "
                "production lines operated. After installation, all lines resumed but the new "
                "systems reduced each line's throughput by 10%."
            ),
            "question": "What was the daily production rate after the installation was complete?",
            "answer": "900 units",
        },
        {
            "passage": (
                "When Dr. Patel arrived at the lab at 7 AM, the samples that had been placed "
                "in the incubator the night before were contaminated. The security log showed "
                "no one entered the lab between 11 PM and 7 AM. The building's HVAC system "
                "had undergone maintenance from 2 AM to 4 AM. The incubator's temperature "
                "log showed a spike to 45°C at 2:30 AM, well above the required 37°C."
            ),
            "question": "What most likely caused the contamination?",
            "answer": "The HVAC maintenance disrupted temperature control, causing the incubator to overheat",
        },
        # --- Tracking quantities through changes ---
        {
            "passage": (
                "Elena started her road trip with a full 15-gallon tank. Her car gets 30 miles "
                "per gallon on highways and 20 miles per gallon in cities. She drove 120 miles "
                "on the highway, then 60 miles through the city, then stopped for gas where she "
                "filled up at $4.50 per gallon. She then drove another 90 miles on the highway."
            ),
            "question": "How much did Elena pay for gas at her stop?",
            "answer": "$31.50",
        },
        {
            "passage": (
                "The bookstore ordered 200 copies of a bestseller. In the first week, they sold "
                "35% of their stock. In the second week, they received a restock of 50 copies "
                "and sold 40% of their total stock. The remaining copies were put on a 50% "
                "discount for clearance."
            ),
            "question": "How many copies were put on clearance?",
            "answer": "108",
        },
        # --- Character motivation and subtext ---
        {
            "passage": (
                "Margaret spent three hours preparing her husband's favorite meal for their "
                "anniversary dinner. When Richard arrived home two hours late, he said he'd "
                "already eaten with clients. Margaret smiled, said 'How nice,' and carefully "
                "wrapped the food in plastic. She then went upstairs and began packing a "
                "suitcase."
            ),
            "question": "What is Margaret likely planning to do?",
            "answer": "Leave her husband",
        },
        {
            "passage": (
                "The CEO announced record profits at the all-hands meeting, followed by "
                "a 'strategic restructuring initiative.' HR began scheduling individual "
                "30-minute meetings with employees in the marketing and operations departments. "
                "The IT department was asked to prepare equipment return forms. "
                "The employee parking lot was half empty by Friday."
            ),
            "question": "What is happening at the company?",
            "answer": "Layoffs",
        },
        # --- Misleading details / red herrings ---
        {
            "passage": (
                "Officer Chen investigated the broken window at the jewelry store. "
                "A baseball was found inside near the display case. The display case "
                "was unlocked and empty. The store's security camera had been spray-painted "
                "black from outside before the window broke. A youth baseball game had "
                "been played at the park across the street that afternoon."
            ),
            "question": "Was this likely an accident from the baseball game or a planned robbery?",
            "answer": "Planned robbery",
        },
        {
            "passage": (
                "The restaurant review stated: 'The ambiance was lovely, with soft lighting "
                "and tasteful decor. Our waiter, James, was attentive and knowledgeable about "
                "the wine list. The bruschetta appetizer was a delightful start. For mains, "
                "my steak was cooked precisely to the medium-rare I requested, while my "
                "companion's salmon was fresh and flavorful. The crème brûlée, however, "
                "was clearly made from a packet mix. For $85 per person before drinks, "
                "I expected every course to meet the same standard.'"
            ),
            "question": "What is the overall sentiment of this review?",
            "answer": "Mostly positive but disappointed, especially given the price",
        },
        # --- Numerical reasoning from text ---
        {
            "passage": (
                "The school board reported that enrollment dropped 15% from last year's "
                "2,000 students. However, the new residential development brought in "
                "enough families to add 250 students mid-year. The board needs to maintain "
                "a 1:20 teacher-to-student ratio. They currently have 95 teachers."
            ),
            "question": "Does the school need to hire or lay off teachers, and how many?",
            "answer": "Lay off 3 teachers",
        },
        {
            "passage": (
                "The charity auction raised funds from three sources: 40% from silent auction "
                "items, 35% from the live auction, and the remainder from direct donations. "
                "The silent auction brought in $24,000. The live auction's top item — a vacation "
                "package — sold for $8,000, which was roughly 38% of the live auction total."
            ),
            "question": "Approximately how much came from direct donations?",
            "answer": "$15,000",
        },
        # --- Temporal sequence reconstruction ---
        {
            "passage": (
                "By the time the ambulance arrived, the witnesses had already given their "
                "accounts to Officer Diaz. Mrs. Kim said she heard the crash from her "
                "kitchen while making lunch. Mr. Torres saw the red car run the stop sign "
                "from the bus stop where he was waiting for the 12:15 bus. The bus had not "
                "yet arrived. The 911 call was logged at 12:08 PM. The ambulance response "
                "time was 7 minutes."
            ),
            "question": "What is the latest possible time the accident occurred?",
            "answer": "12:08 PM",
        },
        {
            "passage": (
                "The archaeologist's journal read: 'Layer C sits directly above Layer D and "
                "below Layer B. Pottery fragments in Layer C match the style from roughly "
                "500 BCE. Layer A, the topmost layer, contains coins dated 100 CE. Layer D "
                "contains no datable artifacts but lies directly above bedrock. Layer B "
                "contains tools similar to those found at a nearby site dated 200 BCE.'"
            ),
            "question": "List the layers from oldest to youngest.",
            "answer": "D, C, B, A",
        },
        # --- Inference about what is NOT stated ---
        {
            "passage": (
                "The job listing requires: a bachelor's degree in computer science or "
                "equivalent experience, 5+ years of professional experience, proficiency "
                "in Python and Java, and familiarity with cloud platforms. The listing notes "
                "that a master's degree can substitute for 2 years of experience. "
                "Candidate A has a master's in CS and 3 years of experience with Python, "
                "Java, and AWS. Candidate B has no degree, 8 years of experience, and "
                "knows Python, Java, JavaScript, and Azure."
            ),
            "question": "Which candidate(s) meet ALL the listed requirements?",
            "answer": "Both candidates meet the requirements",
        },
        # --- Understanding scale and proportion ---
        {
            "passage": (
                "The city's annual budget allocates $50M to education, $30M to public safety, "
                "$15M to infrastructure, and $5M to parks. The mayor proposes cutting each "
                "department by 8% to fund a new $8M technology initiative."
            ),
            "question": "Will the proposed cuts fully fund the technology initiative?",
            "answer": "Yes, the 8% cuts total $8M which exactly covers the initiative",
        },
        # --- Distinguishing correlation from causation ---
        {
            "passage": (
                "A study found that towns with more ice cream shops per capita had higher "
                "rates of drowning. The study was conducted across 200 towns during summer. "
                "Towns near lakes and beaches tended to have more ice cream shops. "
                "The study did not control for proximity to water."
            ),
            "question": "Does eating ice cream cause drowning? Explain why or why not based on the passage.",
            "answer": "No, proximity to water is a confounding variable that explains both more ice cream shops and more drownings",
        },
    ]

    examples = [
        dspy.Example(
            passage=d["passage"], question=d["question"], answer=d["answer"]
        ).with_inputs("passage", "question")
        for d in data
    ]

    split_idx = int(len(examples) * 0.7)
    trainset = examples[:split_idx]
    devset = examples[split_idx:]

    return trainset, devset


# =============================================================================
# Main Dataset Selection Function
# =============================================================================
def get_dataset(
    dataset_type: Literal["multihop", "math", "sentiment", "reading"] = "multihop",
) -> tuple[list[dspy.Example], list[dspy.Example], str]:
    """
    Get a challenging dataset for DSPy optimization.

    Args:
        dataset_type: Type of dataset to load
            - "multihop": Multi-hop reasoning (default)
            - "math": Math word problems
            - "sentiment": Contextual sentiment analysis
            - "reading": Reading comprehension with inference

    Returns:
        tuple: (trainset, devset, description)
    """

    datasets = {
        "multihop": (
            get_multihop_reasoning_dataset,
            "Multi-hop Reasoning - deep chains with distractors and negation",
        ),
        "math": (
            get_math_word_problems_dataset,
            "Math Word Problems - multi-step with unit traps and edge cases",
        ),
        "sentiment": (
            get_sentiment_analysis_dataset,
            "Contextual Sentiment Analysis - sarcasm, irony, double negatives",
        ),
        "reading": (
            get_reading_comprehension_dataset,
            "Reading Comprehension - dense passages with implicit inference",
        ),
    }

    if dataset_type not in datasets:
        raise ValueError(
            f"Unknown dataset type: {dataset_type}. "
            f"Choose from: {list(datasets.keys())}"
        )

    loader_fn, description = datasets[dataset_type]
    trainset, devset = loader_fn()

    return trainset, devset, description


# =============================================================================
# Dataset Statistics
# =============================================================================
def print_dataset_info(
    trainset: list[dspy.Example], devset: list[dspy.Example], description: str
):
    """Print information about a dataset."""
    print("\n" + "=" * 70)
    print(f"Dataset: {description}")
    print("=" * 70)
    print(f"Training examples: {len(trainset)}")
    print(f"Development examples: {len(devset)}")
    print(f"Total examples: {len(trainset) + len(devset)}")
    print("\nSample training example:")
    if trainset:
        example = trainset[0]
        for key, value in example.items():
            if not key.startswith("_"):
                label = key.capitalize()
                # Truncate long values for display
                val_str = str(value)
                if len(val_str) > 100:
                    val_str = val_str[:97] + "..."
                print(f"  {label}: {val_str}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    """Test the datasets."""
    print("\n🎯 Testing Challenging Datasets for DSPy Optimization\n")

    dataset_types: list[Literal["multihop", "math", "sentiment", "reading"]] = [
        "multihop",
        "math",
        "sentiment",
        "reading",
    ]
    for dtype in dataset_types:
        trainset, devset, description = get_dataset(dtype)
        print_dataset_info(trainset, devset, description)
