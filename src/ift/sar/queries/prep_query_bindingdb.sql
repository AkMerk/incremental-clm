-- Create indexes to optimize query performance
CREATE INDEX IF NOT EXISTS idx_polymer_display_name ON polymer (display_name);
CREATE INDEX IF NOT EXISTS idx_polymer_source_organism ON polymer (source_organism);
CREATE INDEX IF NOT EXISTS idx_enzyme_reactant_set_id ON enzyme_reactant_set (reactant_set_id);
CREATE INDEX IF NOT EXISTS idx_cobweb_bdb_reactant_set_id ON cobweb_bdb (reactant_set_id);
CREATE INDEX IF NOT EXISTS idx_monomer_id ON monomer (monomerid);
-- CREATE INDEX IF NOT EXISTS idx_monomer_struct_monomerid ON monomer_struct (monomerid);  # OLD VERSION
CREATE INDEX IF NOT EXISTS idx_ki_result_reactant_set_id ON ki_result (reactant_set_id);
CREATE INDEX IF NOT EXISTS idx_entry_entryid ON entry (entryid);
CREATE INDEX IF NOT EXISTS idx_entry_citation_entryid ON entry_citation (entryid);
CREATE INDEX IF NOT EXISTS idx_entry_citation_articleid ON entry_citation (articleid);
CREATE INDEX IF NOT EXISTS idx_article_articleid ON article (articleid);
CREATE INDEX IF NOT EXISTS idx_ki_result_entryid_assayid ON ki_result (entryid, assayid);
CREATE INDEX IF NOT EXISTS idx_assay_entryid_assayid ON assay (entryid, assayid);

-- Retrieve compound and activity data for enzyme-polymer relationships
SELECT
    -- Compound details
    m.smiles_string,
    m.inchi,
    -- ms.cd_smiles, # OLD VERSION
    -- Affinity and activity values
    c.affinity_type,
    c.affinity_value,
    c.affinity_value_display,
    k.kd,
    k.ki,
    k.ec50,
    k.ic50,
    -- Reference identifiers
    art.pmid,
    art.doi,
    -- Descriptions and comments
    ass.description,
    art.title,
    art.abstract,
    ers.comments,
    -- Target and species information
    p.display_name AS target,
    c.source_organism AS species
FROM enzyme_reactant_set ers
LEFT JOIN cobweb_bdb c
    ON c.reactant_set_id = ers.reactant_set_id
LEFT JOIN monomer m
    ON m.monomerid = c.monomer_id
-- LEFT JOIN monomer_struct ms # OLD VERSION
    -- ON m.monomerid = ms.monomerid
LEFT JOIN ki_result k
    ON k.reactant_set_id = ers.reactant_set_id
LEFT JOIN entry e
    ON ers.entryid = e.entryid
LEFT JOIN entry_citation ec
    ON e.entryid = ec.entryid
LEFT JOIN article art
    ON art.articleid = ec.articleid
LEFT JOIN assay ass
    ON ass.entryid = k.entryid
    AND k.assayid = ass.assayid
LEFT JOIN polymer p
    ON ers.enzyme_polymerid = p.polymerid
WHERE TRUE
{%- for condition, values, operator in [
    ("like", like, "LIKE"),
    ("notlike", notlike, "NOT LIKE")
] if values %}
    AND (
        {%- for item in values %}
            {%- if not loop.first %} OR {% endif -%}
            p.display_name {{ operator }} '{{ item }}'
        {%- endfor %}
    )
{%- endfor %}
    AND p.source_organism LIKE 'Human';
