## Project Status

This repository is an archived snapshot of a completed research project: *Which artificial intelligence and natural language processing techniques are effective at quantifying and identifying echo chambers on the internet?*, done for Scientific Research at Westtown School, published 2026. 

The study is finished and the repository is no longer under active development. It captures the code, analysis, and write-ups as they stood at the end of the project. There is unfortunately no meaningful version or development history captured. The pipeline runs against Cornell ConvoKit's `reddit-corpus-small` (a 2018 Reddit archive); `requirements.txt` pins the package versions it was last run with, except ConvoKit, which was moved from 4.0.0 to 4.1.2 in December 2026 because 4.0.0 required LLM packages (`unsloth`, `tensorflow`) that no longer install on macOS; the pipeline's use of ConvoKit (`Corpus`, `download`) is unchanged between the two. Dependencies may be outdated, and the codebase is not guaranteed to work with current software versions. Generally speaking, the code itself is no longer guaranteed to run without modification and is provided for reference only.

*This repository is maintained for archive purposes only.*

### Authoritative write-ups

For the full study, including methodology, figures, and results, see:

- **[Research paper](project/final_paper/research_paper_final.pdf)** ([abstract](project/final_paper/abstract_final.pdf)) — full technical documentation and findings
- **[Conference poster](project/poster/research_poster_final.pdf)** — visual summary of methodology and results

Supporting document: [methods](project/methods.pdf).
