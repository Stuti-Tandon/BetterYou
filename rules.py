"""Rule-based daily plan shared by the app and the notebook (not ML)."""


def build_daily_plan(values):
    morning, afternoon, evening = [], [], []
    priorities = []

    if values["sleep_hours"] < 7:
        morning.append("Start gently and choose one realistic priority task.")
        evening.append("Aim for an earlier, consistent bedtime tonight.")
        priorities.append("Protect your sleep tonight; aim for 7–9 hours.")
    else:
        morning.append("Use your best-energy period for your most important task.")
        evening.append("Keep a consistent wind-down and sleep routine.")

    if values["steps"] < 5000:
        morning.append("Take a 10-minute walk to get moving.")
        priorities.append("Take a 10-minute walk after lunch.")
    else:
        afternoon.append("Add a short movement break between work sessions.")

    if values["exercise_minutes"] < 20:
        afternoon.append("Fit in 15–20 minutes of comfortable movement if possible.")
        priorities.append("Make time for a little movement today.")

    if values["screen_time_hours"] > 6:
        afternoon.append("Take a screen-free break and silence non-essential alerts.")
        evening.append("Reduce recreational screen time before bed.")
        priorities.append("Take one intentional screen-free break.")
    else:
        afternoon.append("Continue taking short breaks away from your screen.")

    if values["caffeine_mg"] > 300:
        evening.append("Avoid adding caffeine late in the day; consider your usual intake and sensitivity.")
    else:
        evening.append("Keep caffeine earlier in the day if it affects your sleep.")

    if values["mood_score"] <= 4:
        morning.append("Begin with a manageable task and give yourself a short reset break.")
        priorities.append("Take five minutes for a calming reset or something you enjoy.")

    def unique(items):
        output = []
        for item in items:
            if item not in output:
                output.append(item)
        return output[:2]

    morning, afternoon, evening = unique(morning), unique(afternoon), unique(evening)
    priority = priorities[0] if priorities else "Choose one meaningful task and give it your full attention."
    return {"morning": morning, "afternoon": afternoon, "evening": evening, "priority": priority}
