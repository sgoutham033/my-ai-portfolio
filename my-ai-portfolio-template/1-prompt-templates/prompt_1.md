# Prompt 01: structured prompt

**Task:** Text generation

## Weak prompt (before)
```
Explain photosynthesis.
```

## Improved prompt (after)
```
ROLE: Your biology teacher
TASK: Explain photosynthesis to class 8 students
CONTEXT: They are studying for their exams
INSTRUCTIONS / CONSTRAINTS: Explain in 5 bullet points with 100 words
```

## Scores (1 to 5)
| Tool | Version | Relevance | Format | Tone | Accuracy |
|------|---------|-----------|--------|------|----------|
| ChatGPT | before | 5 | 4 | 4 | 5 |
| ChatGPT | after | 5 | 5 | 4 | 5 |
| Gemini | before | 4 | 5 | 3 | 5 |
| Gemini | after | 5 | 4 | 3 | 5 |
| Claude | before | 5 | 4 | 3 | 5 |
| Claude | after | 5 | 5 | 4 | 5 |
| Copilot | before | 5 | 5 | 4 | 5 |
| Copilot | after | 5 | 5 | 4 | 5 |

## Failure observed
No tone after prompt engineering, 
## Change made
Followed structured prompt instead of normal/ vague prompt
## Result after change
Improved 

## Honest conclusion
claude, copilot and gemini are better than other after the prompt engineering
