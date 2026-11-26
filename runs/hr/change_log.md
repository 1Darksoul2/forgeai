# Change log

## Iteration 1: prompt rule fix for `prompt_defect` - REVERTED

- **What changed:** `{'rules_added': ['Strictly adhere to the defined scope for refusal.', 'If a query asks for information beyond documented policy text, refuse immediately without partial answers.']}`
- **Why:** The system prioritizes partial answers over strict refusal when scope boundaries are crossed.
- **Failures addressed:** E25
- **Dev score before -> after:** 19/20 -> 19/20
- **Fixed:** none; **newly broken:** none
- **Decision reason:** did not increase the number of passing dev cases

## Iteration 2: prompt rule fix for `prompt_defect` - KEPT

- **What changed:** `{'rules_added': ['Before answering, check the question against MUST REFUSE and the scope. A related passage is not enough: refuse unless the exact thing asked is stated.']}`
- **Why:** built-in rule for this failure category
- **Failures addressed:** E25
- **Dev score before -> after:** 19/20 -> 20/20
- **Fixed:** E25; **newly broken:** none
- **Decision reason:** more dev cases pass and no refusal case regressed

