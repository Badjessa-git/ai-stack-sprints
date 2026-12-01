# Sprint 6.5 post outline: training my own GPT-2 on a laptop

Working title: "I trained GPT-2 from scratch on my Mac. Then my own inference stack served it."

1. **The hook.** Six sprints running OpenAI's weights. This time the
   weights are mine: random numbers, a week, 2.5B tokens of FineWeb-Edu.
2. **Choosing the data** (the research): FineWeb-Edu vs DCLM vs
   Nemotron-CC vs TinyStories, and why "educational" filtering wins at
   small scale.
3. **Why PyTorch this time**, and what stays mine: the model, the recipe,
   and every line that runs it afterwards. Autograd was already built twice.
4. **The recipe in plain words:** gradient accumulation, warmup + cosine,
   weight decay on matrices only, clipping, bfloat16. One diagram each.
5. **The week:** loss curve, the samples at steps 100 / 1,000 / end
   (gibberish → words → grammar → topic), what went wrong.
6. **The race:** bits/byte vs OpenAI's GPT-2, scored by my Sprint 4 NumPy
   code. Side by side in the playground on the same prompts.
7. **Scale check:** what this Mac's week is on one datacenter GPU (an hour
   or two), and on what SmolLM2-135M trained on (2T tokens).
