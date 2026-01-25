-- Retrieve the canonical SMILES for compounds active against human targets
SELECT cs.canonical_smiles
FROM activities AS ac
JOIN compound_structures AS cs
    ON ac.molregno = cs.molregno
JOIN assays AS a
    ON ac.assay_id = a.assay_id
WHERE a.tid IN (
    -- Select target IDs (tid) associated with human targets (tax_id = 9606)
    SELECT td.tid
    FROM target_dictionary AS td
    WHERE td.tax_id = 9606
)
-- Filter for compounds with pChEMBL value > 6
AND ac.pchembl_value > 6;
