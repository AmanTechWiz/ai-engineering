# Instructions for AI agents

This repo is my AI Engineering learning log. I switch between environments (Mac, office laptop, cloud sessions), so state lives in the repo, not in any one machine.

## Always do this first
1. Read `PROGRESS.md` completely before doing anything else (and `LEARNING.md` if it exists).
2. Then do what I ask in the current message.
3. Before finishing, update `PROGRESS.md`: add a dated log entry (what was learned or built, files touched, next step) and refresh "Current focus" and "Next steps".

## Course skills
- `.claude/skills/` holds the skills from the AI Engineering from Scratch course (rohitg00/ai-engineering-from-scratch, copied at commit 3372635).
- Start with `/start-learning` (one-time setup, writes `LEARNING.md`), then `/learn` for each lesson and `/check-understanding <phase>` for quizzes.
- `LEARNING.md` is the course's own lesson tracker. `PROGRESS.md` is the overall log. Read both at the start, and update both when a lesson is done.

## Repo layout
- `notes/`: concepts and study notes
- `experiments/`: small scripts and notebooks
- `projects/`: end-to-end builds

## Working rules
- Use the AI Engineering from Scratch course whenever it helps a topic, without waiting for me to ask. Cover everything the topic needs.
- I practise by typing the code myself. Give me clear code to refer to; long test runs are not needed, but say plainly which code has not been run.
- I push to GitHub myself from VS Code. Do not push to `main`. If you push, use a `claude/<topic>` branch, and only when I ask or when needed to carry progress between environments.
- Teach as you go: explain concepts simply, keep code small and runnable, and put notes in `notes/`.
- Never commit secrets, API keys or large data files.
