# Label review, December 2026

All 92 page labels were compared with the text of the seven PDFs (versions in `docs/EVALUATION.md`). The review looked at the papers only, not at any retrieval score.

Status: applied to `gold.jsonl`, approved by the author of the labels. 27 of the 92 questions changed (q070 is in both lists). No score was used to choose a change.

A page was added only if a reader could answer the full question from that page alone.

## A. Labels that contain a wrong page (12)

The dropped page does not contain the answer.

| Question | Split | Now | Proposed | Evidence |
| --- | --- | --- | --- | --- |
| q003 | dev | 5 | 6 | The reason (the LLM otherwise invents functions that do not exist) is in section 4.3 on page 6. Page 5 only says that functions are used. |
| q017 | dev | 5, 6 | 5 | ANTLR4 is named on page 5. Page 6 does not mention a parser. |
| q043 | dev | 13, 14 | 5, 14 | 231 samples and 77 intents are in section 5.1 (page 5) and Table 1 (page 14). Page 13 has neither number. |
| q044 | test | 6, 7 | 6, 15 | The 80% accuracy is on pages 6 and 15. Page 7 is limitations and broader impact. |
| q062 | test | 6, 7 | 7 | The four trajectory types and Table 1 are on page 7. Page 6 only introduces the gridworld. |
| q065 | dev | 8, 9 | 9 | The comparison with reward misspecification is on page 9. Page 8 only mentions the term when explaining a name change. |
| q069 | test | 8, 9 | 8 | The manager role and the 60 seconds are on page 8 only. |
| q070 | dev | 9, 10 | 10 | The four levels are listed on page 10. Page 9 is about drift detection. |
| q071 | test | 22, 23 | 23 | The counts (149 and 362) are in Table 13 on page 23. Page 22 defines the metrics. |
| q077 | dev | 8, 9 | 8 | The false-negative trade-off is explained on page 8 only. |
| q078 | test | 11, 12 | 12 | The comment on LangSmith's false positive rate is on page 12 only. |
| q085 | dev | 6, 7 | 7 | FPETS is defined on page 7 (Definition 4.1). Page 6 does not mention it. |

## B. Pages that also answer the question but were not labelled (16)

Without them, a method that returns one of these pages would be scored as a miss.

| Question | Split | Add page | Evidence |
| --- | --- | --- | --- |
| q002 | test | 18 | Appendix .13 describes retrieval of the most similar past cases. |
| q020 | test | 2 | The introduction lists the four enforcement mechanisms. |
| q029 | dev | 1 | The abstract gives the number of vulnerable applications. |
| q031 | dev | 1 | The abstract gives the number of vendors. |
| q032 | dev | 2 | The introduction names the three components. |
| q038 | test | 1 | The introduction gives the factors. |
| q041 | dev | 2, 3, 10 | Each page names Colang as the modelling language. |
| q045 | dev | 11 | Appendix D.1 describes the same consistency check. |
| q048 | test | 14 | Appendix G.2.1 describes the order of the two rails. |
| q052 | test | 14 | Appendix G.2.1 repeats the share of blocked harmful prompts. |
| q058 | dev | 7 | The caption of Figure 7 repeats the rate and n. |
| q061 | test | 7 | The caption of Figure 7 describes how actor and critic differ. |
| q068 | test | 2, 16, 19 | Table 1 and appendices A.1 and A.2 name the three dimensions. |
| q070 | dev | 20, 22 | Both pages list the four levels. |
| q076 | dev | 19 | Appendix A.2 gives the reason for equal weights. |
| q079 | dev | 10 | Explains the harm of abrupt termination. |

q041 and q068 now have four pages, because each of the four answers the question.

## C. Considered and not added (3)

These pages support the answer, but it is not clear that they are enough on their own.

| Question | Split | Page | Evidence |
| --- | --- | --- | --- |
| q003 | dev | 10 | The ablation shows what is lost when the toolbox is removed. |
| q012 | dev | 9 | Says LlamaGuard fails for agents because it was built for content moderation. |
| q089 | dev | 11 | The appendix explains why access control models fail for agents. |
