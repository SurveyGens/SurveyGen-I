from datetime import datetime

def log_step(state,agent, thought, observation=""):
    log = {
        "agent": agent,
        "time": datetime.now().isoformat(timespec="seconds"),
        "thought": thought,
        "observation": observation,
    }

    print(f"[{log['time']}] [{log['agent']}] {log['thought']}")
    print(f"→ {log['observation']}")
    print("-" * 80)


def log_event(thought, observation=None):
    from datetime import datetime
    time_str = datetime.now().isoformat(timespec="seconds")
    print(f"[{time_str}] {thought}")
    if observation:
        print(f"→ {observation}")
    print("-" * 80)
