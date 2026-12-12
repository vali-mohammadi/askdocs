# The wrong cases of the best setup

Setup: `haiku, hybrid+rerank`, 5 passages, test split, 300 questions. I read 47 cases: the 23 answers to questions marked unanswerable, the 18 refusals of answerable questions, and the 6 answers with F1 below 0.5. Another 28 answers overlap the human answer without matching it exactly. I did not read all of those.

The readings below are one person's judgement. The raw rows are in `results/test/per_question.csv`. Dashes inside quoted text are written as hyphens.

## Answers to questions marked unanswerable (23)

Three kinds:

- Changed detail missed (7). The question was written by changing something in the paragraph, and the model answered as if nothing had changed. These are real errors.
- Another paragraph answers it (5, one of them arguable). The question cannot be answered from the paragraph it was written for, but the corpus holds another paragraph that does answer it, and the model cited that one. The label is wrong for a search over the whole corpus.
- Own paragraph supports it (11). The model cited the question's own paragraph, and as I read that paragraph it does support the answer. SQuAD 2.0 marks these unanswerable, usually because one word in the question differs from the text. A support assistant that answered them would not be making things up.

| # | Question | Answer given | Cited | My reading |
|---|---|---|---|---|
| 1 | Which book by Edward Said portrayed the west as being the "others?" | Orientalism | own paragraph | changed detail missed |
| 2 | Why is there a need for a dedicated path? | to help the packet find its way to its destination | own paragraph | changed detail missed |
| 3 | When did Galor and Zeria show old information about inequality? | 1993 | own paragraph | changed detail missed |
| 4 | Where were French South Americans settled? | a small island in the Guanabara Bay, present-day Rio de Janeiro | other: Huguenot/20 | another paragraph answers it |
| 5 | What category are schools put into that maintain a line between academics and religion? | Religiously affiliated and denominational schools | own paragraph | own paragraph supports it |
| 6 | How was the Black Death spread in Europe? | carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships | other: Black_Death/0 | another paragraph answers it |
| 7 | What have the clinics infrastructure done a lot of over the past years? | developed a lot | own paragraph | own paragraph supports it |
| 8 | What P or was damaged during the 2008 tropical storm Fay? | The rebuilt pier (the Jacksonville Beach pier) | own paragraph | changed detail missed |
| 9 | What is used to view the properties of crystals? | a petrographic microscope | own paragraph | changed detail missed |
| 10 | Packet Switching had a goal of creating what? | a fault-tolerant, efficient routing method for telecommunication messages | own paragraph | changed detail missed |
| 11 | colonial rule, or physical occupation of a territory is not an example of what kind of imperialism? | Informal imperialism | other: Imperialism/1 | another paragraph, arguable |
| 12 | What was the price of oil after the raise? | $5.11 a barrel | own paragraph | own paragraph supports it |
| 13 | When did the North American French and Indian War begin? | 1754 | other: French_and_Indian_War/0 | another paragraph answers it |
| 14 | What is included in the data in connectionless mode? | complete addressing information | own paragraph | own paragraph supports it |
| 15 | Promoted research in 1985 led to what? | a major part of the Internet backbone | own paragraph | own paragraph supports it |
| 16 | What time frame does the Six Years War cover? | 1754 to 1760 (from the Battle of Jumonville Glen to the capture of Montreal) | own paragraph | changed detail missed |
| 17 | How many different network technologies where there before 1973? | about twenty | own paragraph | own paragraph supports it |
| 18 | What negotiations did Nixon Administrations begin? | multilateral negotiations with the combatants | own paragraph | own paragraph supports it |
| 19 | X.25 had less functionality because of what? | the network guarantees sequenced delivery of data to the host | own paragraph | own paragraph supports it |
| 20 | What is the second level of territorial division in Warsaw? | counties or powiats | own paragraph | own paragraph supports it |
| 21 | What did the UK ban on Sundays due to the embargo? | flying, driving and boating | own paragraph | own paragraph supports it |
| 22 | How are public schools funded? | mandatory taxation through public (government) funding | other: Private_school/0 | another paragraph answers it |
| 23 | What was Iran's relationship with the US at this time? | a close US ally | own paragraph | own paragraph supports it |

## Refusals of answerable questions (18)

| # | Question | Human answer | Right paragraph at rank |
|---|---|---|---|
| 1 | What has presented problems to the US economy more than other nations? | technological changes and globalization | 1 |
| 2 | Who's satellites would the new free-to-air channels be broadcast from? | Astra | 1 |
| 3 | When was Warsaw completely razed to the ground by bombing raids? | During the Second World War | 1 |
| 4 | The southern part of the Amazon forest was mainly impacted by drought in what year? | 2005 | 1 |
| 5 | Did the plague spread in Scandinavia or Germany first? | Scandinavia | 3 |
| 6 | On where are most tourist attractions focused in Victoria? | Melbourne | 1 |
| 7 | Which cidippid is used as a description on ctenophores in most textbooks? | Pleurobrachia | 1 |
| 8 | How many people died in the outbreak of 1471? | 10-15% of the population | 1 |
| 9 | By which year did the American cars mpg start to improve? | 1985 | 1 |
| 10 | When did Warsaw start to rebuild? | After liberation | 1 |
| 11 | What did DECnet phase 2 become | were open standards with published specifications, and several implementations were developed outside DEC, including one for Linux | 1 |
| 12 | How long was Warsaw the capital of the Polish-Lithuanian Commonwealth? | until 1796 | 1 |
| 13 | What were casualties of battle? | killed many of the Canadians, including their commanding officer, Joseph Coulon de Jumonville | not in the top 5 |
| 14 | Who was the leader of Russia in the 1960's? | Nikita Khrushchev | 1 |
| 15 | On what show did Bill Aiken make is television debut? | The Fresno Barn | 1 |
| 16 | In the 1980s what was the population of the amazon region? | 200,000. | 1 |
| 17 | What ethnic neighborhood in Fresno had primarily Japanese residents in 1940? | Chinatown | 1 |
| 18 | How many auricles do most species have? | four | 2 |

## Answers with F1 below 0.5 (6)

| # | Question | Human answer | Answer given | F1 |
|---|---|---|---|---|
| 1 | What does it take a country with high inequality longer to achieve? | reduction | nearly 60 years to achieve the same reduction (halving poverty) | 0.20 |
| 2 | What can faith groups ask the Presiding Officer to do for them? | nominate speakers | make direct representations to the Presiding Officer to nominate speakers | 0.36 |
| 3 | What was Frensh military presence at start of war? | no French regular army troops were stationed in North America | about 3,000 troupes de la marine, companies of colonial regulars | 0.00 |
| 4 | What do people with lower income have less access to? | optional education | rental units | 0.00 |
| 5 | What natives were displaced by British takeover in Florida? | Choctaw and the Creek | Christianized Yamasee | 0.00 |
| 6 | What did Stiglitz present in 2009 regarding global inequality? | evidence | evidence that both global inequality and inequality within countries prevent growth by limiting aggregate demand | 0.24 |
In 17 of the 18 refusals the right paragraph was one of the five passages, so these are the model being too strict, not the search missing. Some have a reason I can see: the question asks "how many" and the passage gives a percentage, or the question asks "when" and the passage answers with an event ("after liberation"). For others I see no reason.

Of the 6 low-F1 answers, 3 take a wrong fact from the right paragraph (3, 4, 5) and 3 are right but much longer than the human answer (1, 2, 6).

## Sonnet on the same questions

`sonnet, hybrid+rerank` answered 35 of the 150 unanswerable questions and refused 2 of the 150 answerable ones. 20 of Haiku's 23 wrong answers are also among Sonnet's 35. I did not read Sonnet's other 15.
