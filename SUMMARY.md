# In plain words: can a simulated brain tell which reels will do well?

*A short summary of the study for readers who are not researchers. The full paper is in [`paper/paper.pdf`](paper/paper.pdf).*

## The idea

Scientists have shown that brain scans of a few dozen people watching a video can forecast how the video does with the public. Scanning people is slow and expensive, so nobody uses it for everyday content.

Meta has released a computer model called TRIBE v2. You give it a video, and it estimates how an average person's brain would respond, second by second, with no scanner and no viewers. Some tools already turn that estimate into a "will this go viral" score.

Running reels through the model is exactly what it is for. What Meta does not claim is the next step: that the simulated brain response tells you how a video will perform. That step is what we tested, on real Instagram Reels.

## What we did

- We took 80 reels from one channel of narrated folk tales, and 14 reels from a second, very different channel of short AI film clips.
- We ran every reel through TRIBE v2 to get its simulated brain response.
- We compared that with what really happened on Instagram: how much of each reel people watched, how many seconds they watched, how often they shared or saved it, and how many views it got.
- We wrote down our tests before looking at the results, and we kept the newest reels aside so the method could be checked on reels it had never seen.

![What the model produces: a simulated brain response for one moment of a reel, and where the spoken words change it](paper/figures/fig_brain_example.png)

*Left: the simulated brain response to one second of one reel. Right: the areas that change when the model is also given the spoken words, averaged over 80 reels. This picture only shows what the model produces; it is not a result.*

## What we found

| What we tried to predict | Did it work? |
|---|---|
| Views | No |
| Shares and saves | No |
| A ready-made "viral score" built on the brain model | No value for anything we measured |
| How much of a reel people watch, inside one channel | It looked promising on the reels we trained on, and the gain disappeared on new reels |
| How many seconds people watch | Yes, but mostly because longer reels collect more seconds |
| Whether a strong opening sound helps | It looked strong in the first 61 reels and weak in the next 16 to 19 |

So for the things creators care about most, views and shares, the simulated brain told us nothing.

One limit matters here: none of these reels went viral. In the main channel, views ranged from a few hundred to about five thousand. So we tested whether the differences between ordinary reels can be predicted, not whether a hit can be.

## The one result worth following up

We trained a small model on the 80 folk-tale reels and asked it to predict the **share of each reel that people watch** on the second channel, which it had never seen.

It did well. On a scale where 0 means no link and 1 means a perfect match, its predictions scored **0.78**. Short reels are always watched more fully, so we also removed the effect of reel length, and the score was still **0.62**. It only worked when the model was given the spoken words. Without them the two scores fell to 0.44 and 0.10.

![Predicted against real share watched for the 14 reels of the second channel](paper/figures/fig_channel_b.png)

*Each dot is one reel. The closer the dots sit to the line, the better the prediction. Left: the model with the spoken words. Right: without them.*

## Why we are careful about it

- **We noticed it after looking.** It was not one of the tests we wrote down in advance. The test we did write down for the second channel, predicting seconds watched, failed.
- **It rests on 14 reels.** That is very few.
- **It was the best of 32 numbers.** When you look at many numbers, one of them will look good by luck.
- **Both channels belong to the same person**, and both have small audiences.
- **We cannot yet say the "brain" part matters.** The model is built on ordinary measurements of the video, the sound and the words. We did not test whether those alone would do just as well.

## What this means if you make videos

- Be sceptical of brain-based "virality scores". The one we tested predicted nothing in our data.
- Nothing here predicts which ordinary reel gets more views or shares. We had no viral reels, so we could not test whether a hit can be predicted.
- There is an early sign that this kind of model can tell which reels people will watch more of. It is a sign, not proof.

## What happens next

We have written down a new test in advance: the same model, unchanged, on 14 new reels from the second channel. If it predicts them well, the result is confirmed. If it does not, the result was probably luck, although a test this small cannot fully settle it. Either way we will report it.

## Where everything is

- The full paper: [`paper/paper.pdf`](paper/paper.pdf)
- The simulated brain responses for all 94 reels: [doi.org/10.5281/zenodo.24885720](https://doi.org/10.5281/zenodo.24885720)
- The plan, the code and the data tables: this repository. See the [README](README.md).

*Saad Anwer, December 2026. The analysis code and the text were prepared with the assistance of Claude, an AI model made by Anthropic; the author reviewed them and is responsible for the content.*
