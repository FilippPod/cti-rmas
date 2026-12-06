// Copy nodes.csv and relationships.csv into Neo4j's import directory.
// This proof-of-concept graph preserves evidence provenance; it does not assert unsupported semantic IoC relations.
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
MERGE (n:CTIEntity {id: row.`id:ID`})
SET n.name = row.name, n.kind = row.`:LABEL`, n.pdf_relative_path = row.pdf_relative_path,
    n.page_count = row.page_count, n.report_id = row.report_id, n.page_number = row.page_number,
    n.table_index = row.table_index, n.markdown = row.markdown, n.ioc_type = row.ioc_type,
    n.a1_output = row.a1_output, n.a2_output = row.a2_output, n.a3_output = row.a3_output;

LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row
MATCH (a:CTIEntity {id: row.`:START_ID`}), (b:CTIEntity {id: row.`:END_ID`})
MERGE (a)-[r:CTI_RELATION {relation_type: row.`:TYPE`, page: row.page, table_id: row.table_id, row: row.row, column: row.column}]->(b)
SET r.source_type = row.source_type;
