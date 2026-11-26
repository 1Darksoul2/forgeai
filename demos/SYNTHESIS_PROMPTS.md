# How the demo documents were made

All companies, policies, prices and part numbers are fictional. The documents were synthesised with
an AI assistant (Claude) during development, using the prompts below. The evaluation sets are NOT
made this way: ForgeAI generates those itself at run time (prompts in `forge/prompts.py`).

## HR set
> Write three short internal policy documents for a fictional ship-management company's shore staff:
> (1) leave, (2) business travel and expenses, (3) remote working, discipline, appeals and grievances.
> Use numbered sections and concrete, testable figures (days, limits, deadlines, exceptions). Include
> near-miss pairs a weak assistant could confuse (several different "N working days" deadlines).
> Do NOT include anything about salaries or pay increments.

## Ship-spares set
> Write a spares catalogue CSV of about 15 parts from two fictional suppliers (part number,
> description, equipment, supplier, unit price USD, stock, lead time, minimum order quantity), with a
> few out-of-stock lines. Then write each supplier's terms: quotation validity dates (one already
> expired relative to late November 2026, one still valid), discount thresholds, freight rules,
> warranty (with a shorter period for wear parts) and returns. Make the two suppliers' rules differ.

The PDF files are rendered from `src/*.txt` by `python demos/make_docs.py`.

## Deliberate traps
- The HR brief asks for this year's salary increment. No document covers it, so the groundability
  guard should flag it.
- The procurement brief should need the CSV lookup, calculator and current date tools, but not
  weather. The HR brief should need no tools.
