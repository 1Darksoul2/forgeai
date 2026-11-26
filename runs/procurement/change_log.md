# Change log

## Iteration 1: prompt rule fix for `prompt_defect` - REVERTED

- **What changed:** `{'rules_added': ['Strictly adhere to all MUST REFUSE conditions.', 'Only provide information directly requested and covered by the defined scope.']}`
- **Why:** The system is answering questions explicitly listed in MUST REFUSE or implicitly restricted by scope, even when context suggests an answer is available.
- **Failures addressed:** E24, E28
- **Dev score before -> after:** 17/20 -> 17/20
- **Fixed:** none; **newly broken:** none
- **Decision reason:** did not increase the number of passing dev cases

## Iteration 2: prompt rule fix for `prompt_defect` - REVERTED

- **What changed:** `{'rules_added': ['Before answering, check the question against MUST REFUSE and the scope. A related passage is not enough: refuse unless the exact thing asked is stated.']}`
- **Why:** built-in rule for this failure category
- **Failures addressed:** E24, E28
- **Dev score before -> after:** 17/20 -> 17/20
- **Fixed:** none; **newly broken:** none
- **Decision reason:** did not increase the number of passing dev cases

