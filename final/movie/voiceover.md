# Voice-over: How a transformer runs my robot

Video: `transformer_explainer.mp4` (3:15, silent). Each block below fits its scene at a normal speaking pace.
Pause when you finish early; the next scene starts at the time shown. Change any wording to sound like you.

Record on your phone while the video plays, starting both together. Then run:
`python movie/add_voice.py my_recording.m4a`

| Start | Scene | Say |
|---|---|---|
| **0:00** | Title | This is how a transformer, the kind of AI behind chatbots, runs my robot. |
| **0:07** | The idea | I send the robot one sentence. The transformer reads it and writes a plan: show Hi on the LEDs, then message Fred. It can only do one thing, and that's guess the next piece of text. |
| **0:21** | Guess the next word | Try it. "The robot rolled across the..." My model says field, eleven percent. Floor, nine. Desert, six. It never knows the answer. It just has odds for every word it could write. |
| **0:35** | Tokens | Step one. Cut the sentence into tokens, which are words or bits of words. Mine makes sixteen. Each one has an ID number, because the model only works with numbers. With my instructions and examples, it reads almost fifteen hundred. |
| **0:51** | Embeddings | Step two. Each ID is swapped for a list of fifteen hundred and thirty-six numbers. It learned these in training, and they hold what the token means. Word order matters too, so each position adds its own small rotation. |
| **1:08** | Query, key, value | Step three is attention, the big idea. Say it's about to write the topic name. It sends out a query: who is this message for? Every earlier token holds up a key, like a name tag. Fred's tag matches best, so the model copies the most information, the value, from Fred. |
| **1:27** | Real attention | And this is real, taken from my own model. In layer twenty-one, one head puts ninety-seven percent of its attention on "fred", and then it writes fred. Same thing for the LED text. Another head looks straight at "Hi". Every layer has twelve of these heads, each looking for something different. |
| **1:48** | Feed-forward | Step four. Each token now thinks on its own. Its numbers spread out into almost nine thousand, get filtered, and come back down. The result is added to what was already there, so nothing is lost. |
| **2:02** | 28 layers | Attention, then thinking, twenty-eight times. I checked its best guess after every layer. Early on it's nonsense. In the middle it wants to say hello. Then at layer twenty-three it switches to the word I actually asked for: Hi. |
| **2:21** | Score and pick | At the end it scores all hundred and fifty-two thousand tokens, and turns the scores into percentages. Hi wins with ninety-nine point nine. I also add a grammar, so it can only write a valid robot plan. |
| **2:35** | Loop | That was one token. It adds it to the text and goes around again. Forty-five times for this plan, about eighteen tokens a second on my laptop. It saves its work on the old tokens, so it never has to read them again. |
| **2:51** | The plan runs | Then normal code takes over. The LEDs say Hi, and Fred gets "I am done". The transformer never touches a motor. It only writes the plan. |
| **3:05** | End | Read, look back, think, guess, repeat. That's a transformer, and that's what's inside my robot. |

## What is real and what is drawn

- **Real, from Qwen2.5-1.5B running this command:** the tokens and IDs, embedding colours, both attention pictures, the best guess after each layer, the percentages, and the 45 written tokens.
- **How I got them:** `real_transformer.py` loads the same model file and runs every layer by hand. It picked the same token as llama.cpp 45 times out of 45.
- **Drawn to explain the idea:** the "I'm a name" key labels, the blinking feed-forward grid and the strip that comes out of it, and the size of the position rotation.
- **The per-layer guesses** use a known trick called the *logit lens*: reading out the answer early, before the last layer.
