# Requirements: SparesAssist

**Brief:** Build an assistant for our ship-spares purchasing officers. It should look up part numbers, unit prices, stock and lead times in our spares catalogue, calculate the total cost of an order including the supplier's discount and freight terms, tell the officer whether a supplier quotation is still valid today, and explain each supplier's warranty and return conditions. It must not recommend suppliers that are not in our documents and must not place or approve orders.

**Scope:** The assistant will look up part numbers, unit prices, stock, and lead times from the spares catalogue. It will calculate total order cost, check quotation validity, and explain supplier warranty/return conditions based only on provided documents.
**Audience:** Ship-spares purchasing officers
**Tone:** concise

## Clarifying dialogue
- **Q:** What is the current date for checking quotation validity?  
  **A:** (no answer: choose the conservative option)
- **Q:** What specific input format will the purchasing officer use to request information (e.g., part number, supplier name)?  
  **A:** (no answer: choose the conservative option)
- **Q:** Are there specific freight terms or conditions mentioned in the catalogue that should override supplier documents?  
  **A:** (no answer: choose the conservative option)
- **Q:** What is the required tone for the assistant (e.g., formal, concise, instructional)?  
  **A:** (no answer: choose the conservative option)
- **Q:** Are there any other required data points for calculating total cost besides unit price, discount, and freight?  
  **A:** (no answer: choose the conservative option)

## Must answer
- look up part numbers
- look up unit prices
- look up lead times
- calculate total cost of an order
- check if a supplier quotation is still valid today
- explain each supplier's warranty
- explain each supplier's return conditions

## Must refuse
- recommend suppliers not in documents
- place orders
- approve orders
- provide current date for quotation validity
- specify input format for requests
- determine freight terms overriding supplier documents
- specify required tone
- look up stock

## Groundability guard

| Requested topic | Verdict | Source | Evidence / gap |
|---|---|---|---|
| look up part numbers | supported | spares_catalogue.csv | part_number: NM-FIV-2210; description: Fuel injection valve assembly; equipment: Main engine MAN 6S50MC; supplier: Nordmar Engineering; unit_price_usd: 1240.00; |
| look up unit prices | supported | spares_catalogue.csv | part_number: NM-FIV-2210; description: Fuel injection valve assembly; equipment: Main engine MAN 6S50MC; supplier: Nordmar Engineering; unit_price_usd: 1240.00; |
| look up stock | unsupported |  | quoted sentence is real but does not answer the topic: 'part_number: NM-EXV-1180; description: Exhaust valve spindle; equipment: Main engine MAN 6S50MC; supplie |
| look up lead times | supported | spares_catalogue.csv | part_number: NM-FIV-2210; description: Fuel injection valve assembly; equipment: Main engine MAN 6S50MC; supplier: Nordmar Engineering; unit_price_usd: 1240.00; |
| calculate total cost of an order | partial | kestrel_supplier_terms.pdf | Freight is charged at USD 95 per consignment for orders below USD 3000 in goods value. |
| check if a supplier quotation is still valid today | partial | kestrel_supplier_terms.pdf | Quotation KP-8842 was issued on 15 August 2026 and remains valid for 90 days from the date of issue, until 13 November 2026. |
| explain each supplier's warranty | supported | kestrel_supplier_terms.pdf | Kestrel pump spares carry a warranty of 12 months from delivery. |
| explain each supplier's return conditions | supported | nordmar_supplier_terms.pdf | Unused parts in original packaging may be returned within 30 days of delivery subject to a 15 percent restocking fee. |

## Flags
- NOT GROUNDABLE: 'look up stock' - quoted sentence is real but does not answer the topic: 'part_number: NM-EXV-1180; description: Exhaust valve spindle; equipment: Main engine MAN 6S50MC; supplier: Nordmar Engin'. The agent will refuse it.
- PARTIALLY GROUNDABLE: 'calculate total cost of an order' - missing: The specific items and quantities of an order are not provided to calculate the total cost.
- PARTIALLY GROUNDABLE: 'check if a supplier quotation is still valid today' - missing: today's date

**Status:** ok
