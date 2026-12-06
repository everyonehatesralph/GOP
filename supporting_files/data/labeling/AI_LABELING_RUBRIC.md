# AI-assisted labeling rubric

These are the exact instructions the AI annotator (Claude) followed when labeling the
comments. They match the group's labeling guide. The annotator saw only each comment's
id and text: no lexicon scores, no translations, no metadata.

Each comment gets exactly one label:

| Label | Use it for |
|---|---|
| `pos` | Praise, hope, thanks, genuine pride, support, admiration |
| `neg` | Anger, disgust, blame, sadness, complaint, criticism, mockery, hopelessness, **sarcasm** |
| `neu` | Questions, facts, information, calm suggestions, opinions or analysis without clear feeling |
| `skip` | Off-topic (not about garbage, waste, plastic, cleanliness or the video's subject), spam, too short to interpret ("CCTV"), laughing-only emoji, mainly about flood control, or naming a private (non-public) person |

Rules for hard cases:

1. **Meaning beats words.** "Wow galing, ang linis talaga 🙄" is `neg`.
2. **Blame is negative even when calm.** "Walang disiplina ang mga tao" is `neg`.
3. **Mixed feelings: pick the stronger one.** If they are truly equal, `neu`.
4. **Emoji-only:** a clear feeling (hearts, angry faces) gets labeled; laughing-only is `skip`.
5. **Other countries count.** Comments about plastic or garbage elsewhere are on-topic.
6. **Politicians and officials** discussed in connection with the garbage issue are on-topic:
   label the commenter's stance (mocking an official's cleanup stunt is `neg`).
7. **Suggestions:** a calm "dapat may recycling center" is `neu`; one that blames or vents
   frustration ("dapat pagmultahin ang mga walang disiplina!") is `neg`.
8. **Jokes with no clear stance** on the topic are `skip`.

## How the labels were produced

The 1,394 comments were shuffled and split into 4 batches, each labeled by a separate
Claude instance with this rubric. Afterwards, 5 labels were corrected for consistency:

- 2 short comments whose meaning depends on the video were checked against their source
  video and relabeled as sarcasm (`pos` to `neg`): "Proud to be Filipino" on the
  "Philippines #1 in ocean garbage" video, and "A BEAUTIFUL SIGHT TO BEHOLD" on the
  Baclaran garbage video.
- 3 comments only accusing the news outlet of bias were changed from `neg` to `skip`, matching
  how the other batches treated the same kind of comment.

Result: 690 neg, 335 neu, 273 pos, 96 skip.

The group verifies these labels: each member labels 50 random comments blind (without seeing
the AI label) in `verification/verify_M#.csv`. Once those are filled, `outputs/ml_results.txt`
reports the human–AI agreement and Cohen's kappa on those 200.
