# The agent itself runs outside App Lab (~/llm/app/agent.py) and talks to the sketch
# through the board's Bridge router socket. This App Lab side only keeps the app alive.
from arduino.app_utils import App

App.run()
