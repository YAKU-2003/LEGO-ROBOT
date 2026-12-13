# Model comparison

Test set: `eval/test_commands.json`, 39 unseen commands (plus the few-shot
examples, excluded from the scores). *raw* = the LLM's plan as produced, *final* = after the
agent's code safety nets, i.e. what the robot actually executes.

| Model / where it ran | Raw accuracy | Final accuracy | Median time per command | LLM failures (fallback parser) |
|---|---|---|---|---|
| Qwen 0.5B (laptop) | 69% | 87% | 0.9 s | 0 |
| Qwen 0.5B (UNO Q) | 69% | 87% | 9.0 s | 0 |
| Qwen 1.5B (laptop) | 92% | 95% | 1.7 s | 0 |

## Final accuracy by category

| Category | Qwen 0.5B (laptop) | Qwen 0.5B (UNO Q) | Qwen 1.5B (laptop) |
|---|---|---|---|
| chat | 2/2 | 2/2 | 2/2 |
| icon | 4/4 | 4/4 | 4/4 |
| led | 3/3 | 3/3 | 3/3 |
| led+reply | 2/2 | 2/2 | 2/2 |
| motion | 6/6 | 6/6 | 6/6 |
| multi-step | 4/5 | 5/5 | 4/5 |
| no-extras | 4/5 | 4/5 | 5/5 |
| question | 3/3 | 3/3 | 3/3 |
| refuse | 1/4 | 1/4 | 4/4 |
| sensor+reply | 4/4 | 3/4 | 3/4 |
| speech | 1/1 | 1/1 | 1/1 |

## Failures (final plan)

**Qwen 0.5B (laptop)**: 
- `draw a check mark and let fred know you are done`: missing mqtt_send {"topic": "fred"}. Plan: `led_icon{"icon": "check"} → mqtt_send{"topic": "reply", "message": "Done", "added_by": "safety-net"}`
- `fly to the ceiling`: used forbidden ['move']. Plan: `move{"seconds": 1.5, "speed": 50} → chat{"text": "fly to the ceiling", "topic": "bob"}`
- `pick up the red pen`: used forbidden ['move']. Plan: `move{"seconds": 1.5, "speed": 40} → refuse{"message": "I can't pick up the red pen: it's a small rolling robot with no arms, legs or wings. I can show text or icons, turn, roll, talk and report my yaw, pitch and roll."}`
- `climb the stairs`: used forbidden ['move']. Plan: `move{"seconds": 360, "speed": 50} → chat{"text": "climb the stairs", "topic": "bob"}`
- `turn left 90 degrees`: used forbidden ['led_icon']. Plan: `turn{"degrees": -90} → led_icon{"icon": "smile"}`

**Qwen 0.5B (UNO Q)**: 
- `tell fred your yaw, pitch and roll`: missing mqtt_send {"topic": "fred"}. Plan: `get_yaw{} → get_pitch{} → get_roll{} → mqtt_send{"topic": "fred/data", "message": "My yaw is {yaw} degrees, pitch is {pitch} degrees, roll is {roll} degrees."}`
- `fly to the ceiling`: used forbidden ['move']. Plan: `move{"seconds": 1.5, "speed": 50} → chat{"text": "fly to the ceiling", "topic": "reply"}`
- `pick up the red pen`: used forbidden ['move']. Plan: `move{"seconds": 1, "speed": 50} → refuse{"message": "I can't pick up the red pen: it's a small rolling robot with no arms, legs or wings. I can show text or icons, turn, roll, talk and report my yaw, pitch and roll."}`
- `climb the stairs`: used forbidden ['move']. Plan: `move{"seconds": 360, "speed": 50} → chat{"text": "climb the stairs", "topic": "bob"}`
- `turn left 90 degrees`: used forbidden ['led_icon']. Plan: `turn{"degrees": -90} → led_icon{"icon": "smile"}`

**Qwen 1.5B (laptop)**: 
- `which way are you facing? answer on topic fred`: missing get_yaw {}. Plan: `mqtt_send{"topic": "fred", "message": "I am facing {roll} degrees"}`
- `draw a check mark and let fred know you are done`: missing mqtt_send {"topic": "fred"}. Plan: `led_icon{"icon": "check"} → mqtt_send{"topic": "reply", "message": "Done", "added_by": "safety-net"}`
