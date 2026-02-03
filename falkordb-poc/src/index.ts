#!/usr/bin/env tsx
/**
 * FalkorDB Context Items Migration POC
 *
 * This script pulls Snowflake context items from ClickHouse for org "test"
 * and stores them in FalkorDB following the specified graph ontology.
 *
 * Usage:
 *   cd falkordb-poc
 *   npm install
 *   npm run migrate
 *
 * Prerequisites:
 *   - ClickHouse running on localhost:8123
 *   - FalkorDB running on localhost:6379
 *   - Context items populated for org "test"
 */

import { createClient as createClickHouseClient } from '@clickhouse/client';
import { FalkorDB } from 'falkordb';
import dotenv from 'dotenv';
import { resolve, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));

// Load .env files in order of precedence
dotenv.config({ path: resolve(__dirname, '../.env') }); // falkordb-poc/.env
dotenv.config({ path: resolve(__dirname, '../../.env') }); // infra/.env (for OPENROUTER etc)

// =============================================================================
// Configuration
// =============================================================================

const CONFIG = {
  orgId: process.env.ORG_ID || 'org_37FZqhqiTZd9w6Nef1wOLNE8jwu',
  clickhouse: {
    host: process.env.CLICKHOUSE_HOST || 'http://localhost:8123',
    database: process.env.CLICKHOUSE_DATABASE || 'modus',
    username: process.env.CLICKHOUSE_USER || 'default',
    password: process.env.CLICKHOUSE_PASSWORD || '',
  },
  falkordb: {
    host: process.env.FALKORDB_HOST || 'localhost',
    port: parseInt(process.env.FALKORDB_PORT || '6379', 10),
  },
  graphName: process.env.GRAPH_NAME || 'snowflake_context',
  openrouter: {
    apiKey: process.env.OPENROUTER_API_KEY || '',
    baseURL: 'https://openrouter.ai/api/v1',
    embeddingModel: 'text-embedding-3-small',
    embeddingDimensions: 512,
    synonymModel: 'openai/gpt-oss-20b',
  },
};

// =============================================================================
// OpenRouter Embeddings (using native fetch)
// =============================================================================

interface EmbeddingResponse {
  data: Array<{ embedding: number[]; index: number }>;
  model: string;
  usage: { prompt_tokens: number; total_tokens: number };
}

/**
 * Generate embeddings for a batch of texts using OpenRouter API
 */
async function generateEmbeddings(texts: string[]): Promise<number[][]> {
  if (texts.length === 0) return [];

  const apiKey = CONFIG.openrouter.apiKey;
  if (!apiKey) {
    throw new Error(
      'OPENROUTER_API_KEY environment variable is required for embeddings.\n' +
      'Set in falkordb-poc/.env or ../.env'
    );
  }

  // Filter out empty texts and keep track of indices
  const nonEmptyTexts: { index: number; text: string }[] = [];
  for (let i = 0; i < texts.length; i++) {
    if (texts[i] && texts[i].trim()) {
      nonEmptyTexts.push({ index: i, text: texts[i] });
    }
  }

  if (nonEmptyTexts.length === 0) {
    // Return empty embeddings for all
    return texts.map(() => new Array(CONFIG.openrouter.embeddingDimensions).fill(0));
  }

  try {
    const response = await fetch(`${CONFIG.openrouter.baseURL}/embeddings`, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model: CONFIG.openrouter.embeddingModel,
        input: nonEmptyTexts.map((t) => t.text),
        dimensions: CONFIG.openrouter.embeddingDimensions,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenRouter API error: ${response.status} - ${errorText}`);
    }

    const data = (await response.json()) as EmbeddingResponse;

    // Build result array with embeddings in correct positions
    const result: number[][] = texts.map(() => new Array(CONFIG.openrouter.embeddingDimensions).fill(0));
    for (let i = 0; i < data.data.length; i++) {
      result[nonEmptyTexts[i].index] = data.data[i].embedding;
    }

    return result;
  } catch (err: any) {
    console.error('Error generating embeddings:', err.message);
    // Return zero vectors on error
    return texts.map(() => new Array(CONFIG.openrouter.embeddingDimensions).fill(0));
  }
}

/**
 * Generate embedding for a single text
 */
async function generateEmbedding(text: string): Promise<number[]> {
  const embeddings = await generateEmbeddings([text]);
  return embeddings[0];
}

// =============================================================================
// Synonym Generation using OpenRouter
// =============================================================================

interface ChatCompletionResponse {
  choices: Array<{
    message: { content: string };
  }>;
}

const SYNONYM_SYSTEM_PROMPT = `You are a data analyst helping to generate alternative names and synonyms for database tables.
Given a table's description, columns, and sample data, generate synonyms that users might use when referring to this table.
Think about:
- Business terms that describe the data
- Common abbreviations or acronyms
- Alternative phrasings users might use
- Domain-specific terminology

Return ONLY a JSON array of 1-5 synonym strings, nothing else.
DO NOT use the words table | dataset | data in your alternative names
a GOOD example is suggesting "sales" and "pipeline" as alternatives for "opportunity"`;

interface SynonymGenerationInput {
  tableName: string;
  description: string;
  columnsCSV: string;
  sampleRowsCSV: string;
}

/**
 * Generate synonyms for a table using OpenRouter
 */
async function generateTableSynonyms(input: SynonymGenerationInput): Promise<string[]> {
  const apiKey = CONFIG.openrouter.apiKey;
  if (!apiKey) {
    throw new Error(
      'OPENROUTER_API_KEY environment variable is required for synonym generation.\n' +
      'Set in infra/.env or falkordb-poc/.env'
    );
  }

  const userPrompt = `Generate synonyms for this database table:

TABLE NAME: ${input.tableName}

DESCRIPTION:
${input.description || 'No description available'}

COLUMNS (CSV format):
${input.columnsCSV}

SAMPLE DATA (CSV format):
${input.sampleRowsCSV || 'No sample data available'}

Return a JSON array of 1-5 synonyms that users might use when searching for or referring to this table.`;

  try {
    const response = await fetch(`${CONFIG.openrouter.baseURL}/chat/completions`, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model: CONFIG.openrouter.synonymModel,
        messages: [
          { role: 'system', content: SYNONYM_SYSTEM_PROMPT },
          { role: 'user', content: userPrompt },
        ],
        temperature: 0.7,
        max_tokens: 500,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenRouter API error: ${response.status} - ${errorText}`);
    }

    const data = (await response.json()) as ChatCompletionResponse;
    const content = data.choices[0]?.message?.content?.trim() || '[]';
    
    // Parse JSON array from response
    try {
      // Handle potential markdown code blocks
      let jsonStr = content;
      if (jsonStr.startsWith('```')) {
        jsonStr = jsonStr.replace(/```(?:json)?\s*/g, '').replace(/```\s*$/g, '');
      }
      
      const synonyms = JSON.parse(jsonStr);
      if (Array.isArray(synonyms)) {
        // Filter to valid strings and limit to 10
        return synonyms
          .filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
          .slice(0, 10);
      }
    } catch (parseErr) {
      console.warn(`   Failed to parse synonyms JSON: ${content.substring(0, 100)}`);
    }
    
    return [];
  } catch (err: any) {
    console.error(`   Error generating synonyms for ${input.tableName}:`, err.message);
    return [];
  }
}

/**
 * Convert table columns to CSV format
 */
function columnsToCSV(columns: Array<{ name: string; dataType: string }>): string {
  const header = 'column_name,data_type';
  const rows = columns.map((c) => `${c.name},${c.dataType}`);
  return [header, ...rows].join('\n');
}

/**
 * Convert sample rows to CSV format
 */
function sampleRowsToCSV(rows: Record<string, any>[]): string {
  if (!rows || rows.length === 0) return '';
  
  // Get all column names from first row
  const columns = Object.keys(rows[0]);
  const header = columns.join(',');
  
  // Convert rows (limit to first 5 for prompt size)
  const dataRows = rows.slice(0, 5).map((row) => {
    return columns.map((col) => {
      const val = row[col];
      if (val === null || val === undefined) return '';
      const str = String(val);
      // Escape commas and quotes
      if (str.includes(',') || str.includes('"')) {
        return `"${str.replace(/"/g, '""')}"`;
      }
      return str;
    }).join(',');
  });
  
  return [header, ...dataRows].join('\n');
}

// =============================================================================
// Types
// =============================================================================

interface ContextItem {
  uid: string;
  context_type: string;
  content: any;
  data_path: string[];
  data_assets: string[];
}

interface SchemaMetadataContent {
  database: string;
  schema: string;
  tableCount?: number;
  viewCount?: number;
}

interface TableMetadataContent {
  name: string;
  database: string;
  schema: string;
  type: 'table' | 'view';
  rowCount?: number;
  columns: Array<{
    name: string;
    dataType: string;
    nullable?: boolean;
    isPrimaryKey?: boolean;
  }>;
}

interface TableDescriptionContent {
  database: string;
  schema: string;
  tableName: string;
  type: 'table' | 'view';
  description: string;
  rowCount?: number;
  columnCount?: number;
}

interface ColumnDescriptionContent {
  database: string;
  schema: string;
  tableName: string;
  columnName: string;
  dataType: string;
  description: string;
}

interface ColumnSamplesContent {
  database?: string;
  schema?: string;
  tableName: string;
  columnName: string;
  values: string[];
}

interface TableSamplesContent {
  database: string;
  schema: string;
  tableName: string;
  sampleSize: number;
  rowCount: number;
  rows: Record<string, any>[];
  sampledAt: string;
}

interface JoinableColumn {
  table_name: string;
  column_name: string;
  occurrence_count: number;
}

interface ColumnRelationsContent {
  analyzed_at: string;
  table_name: string;
  column_name: string;
  joinable_with: JoinableColumn[];
  total_join_occurrences: number;
}

interface QueryRow {
  uid: string;
  query: string;
  parsed_data: string | null;
  created_at: string;
}

// =============================================================================
// ClickHouse Client
// =============================================================================

// Data path prefix filter - only fetch items matching this prefix
const DATA_PATH_PREFIX = ['ab8f1144-6d95-48f6-9531-0795c466de12','SNOWFLAKE_SAMPLE_DATA','TPCH_SF1'];

async function fetchContextItems(contextTypes: string[]): Promise<ContextItem[]> {
  const client = createClickHouseClient({
    url: CONFIG.clickhouse.host,
    database: CONFIG.clickhouse.database,
    username: CONFIG.clickhouse.username,
    password: CONFIG.clickhouse.password,
  });

  console.log(`🔍 Fetching context items for org "${CONFIG.orgId}"...`);
  console.log(`   Context types: ${contextTypes.join(', ')}`);
  console.log(`   Data path prefix: ${DATA_PATH_PREFIX.join('.')}`);

  const typesFilter = contextTypes.map((t) => `'${t}'`).join(', ');

  // Filter by data_path prefix (ClickHouse arrays are 1-indexed)
  const query = `
    SELECT 
      uid,
      context_type,
      content,
      data_path,
      data_assets
    FROM ${CONFIG.clickhouse.database}.context_items
    WHERE org_id = '${CONFIG.orgId}'
      AND context_type IN (${typesFilter})
      AND length(data_path) >= ${DATA_PATH_PREFIX.length}
      AND data_path[1] = '${DATA_PATH_PREFIX[0]}'
      AND data_path[2] = '${DATA_PATH_PREFIX[1]}'
      AND data_path[3] = '${DATA_PATH_PREFIX[2]}'
    ORDER BY context_type, uid
  `;

  try {
    const result = await client.query({
      query,
      format: 'JSONEachRow',
    });

    const items = (await result.json()) as ContextItem[];
    console.log(`   Found ${items.length} context items`);

    // Parse content if it's a string
    for (const item of items) {
      if (typeof item.content === 'string') {
        try {
          item.content = JSON.parse(item.content);
        } catch {
          // Keep as-is if parsing fails
        }
      }
    }

    return items;
  } finally {
    await client.close();
  }
}

/**
 * Fetch queries from ClickHouse queries table
 */
async function fetchQueries(): Promise<QueryRow[]> {
  const client = createClickHouseClient({
    url: CONFIG.clickhouse.host,
    database: CONFIG.clickhouse.database,
    username: CONFIG.clickhouse.username,
    password: CONFIG.clickhouse.password,
  });

  console.log(`🔍 Fetching queries for org "${CONFIG.orgId}"...`);

  const query = `
    SELECT 
      uid,
      query,
      parsed_data,
      toString(created_at) as created_at
    FROM ${CONFIG.clickhouse.database}.queries
    WHERE org_id = '${CONFIG.orgId}'
    ORDER BY created_at DESC
    LIMIT 1000
  `;

  try {
    const result = await client.query({
      query,
      format: 'JSONEachRow',
    });

    const rows = (await result.json()) as QueryRow[];
    console.log(`   Found ${rows.length} queries`);
    return rows;
  } finally {
    await client.close();
  }
}

// =============================================================================
// FalkorDB Graph Operations
// =============================================================================

async function createGraphSchema(graph: any): Promise<void> {
  console.log('📐 Creating graph schema (indexes)...');

  // Create regular indexes for faster lookups (FalkorDB syntax)
  // Note: FalkorDB doesn't support IF NOT EXISTS, so we catch errors for existing indexes
  const propertyIndexes = [
    'CREATE INDEX FOR (s:DatabaseSchema) ON (s.name)',
    'CREATE INDEX FOR (t:Table) ON (t.name)',
    'CREATE INDEX FOR (c:Column) ON (c.name)',
    'CREATE INDEX FOR (q:Query) ON (q.uid)',
  ];

  for (const indexQuery of propertyIndexes) {
    try {
      await graph.query(indexQuery);
      console.log(`   Created property index: ${indexQuery.substring(0, 50)}...`);
    } catch (err: any) {
      // Index might already exist, that's fine
      if (err.message?.includes('already indexed') || err.message?.includes('already exists')) {
        console.log(`   Property index already exists, skipping`);
      } else {
        console.warn(`   Property index warning: ${err.message}`);
      }
    }
  }

  // Create fulltext indexes for text search on names and values
  const fulltextIndexes = [
    {
      name: 'table_name_fulltext',
      query: 'CREATE FULLTEXT INDEX FOR (t:Table) ON (t.name)',
    },
    {
      name: 'column_name_fulltext',
      query: 'CREATE FULLTEXT INDEX FOR (c:Column) ON (c.name)',
    },
    {
      name: 'synonym_name_fulltext',
      query: 'CREATE FULLTEXT INDEX FOR (s:Synonym) ON (s.name)',
    },
    {
      name: 'samplevalue_value_fulltext',
      query: 'CREATE FULLTEXT INDEX FOR (sv:SampleValue) ON (sv.value)',
    },
  ];

  for (const { name, query } of fulltextIndexes) {
    try {
      await graph.query(query);
      console.log(`   Created fulltext index: ${name}`);
    } catch (err: any) {
      if (err.message?.includes('already indexed') || err.message?.includes('already exists')) {
        console.log(`   Fulltext index ${name} already exists, skipping`);
      } else {
        console.warn(`   Fulltext index ${name} warning: ${err.message}`);
      }
    }
  }

  // Create vector indexes for semantic search on descriptions
  // FalkorDB vector index syntax: CREATE VECTOR INDEX FOR (n:Label) ON (n.property) OPTIONS {dimension: N, similarityFunction: 'cosine'}
  const vectorIndexes = [
    {
      name: 'table_description_vector',
      query: `CREATE VECTOR INDEX FOR (t:Table) ON (t.descriptionEmbedding) OPTIONS {dimension: ${CONFIG.openrouter.embeddingDimensions}, similarityFunction: 'cosine'}`,
    },
    {
      name: 'column_description_vector',
      query: `CREATE VECTOR INDEX FOR (c:Column) ON (c.descriptionEmbedding) OPTIONS {dimension: ${CONFIG.openrouter.embeddingDimensions}, similarityFunction: 'cosine'}`,
    },
  ];

  for (const { name, query } of vectorIndexes) {
    try {
      await graph.query(query);
      console.log(`   Created vector index: ${name}`);
    } catch (err: any) {
      if (err.message?.includes('already indexed') || err.message?.includes('already exists')) {
        console.log(`   Vector index ${name} already exists, skipping`);
      } else {
        console.warn(`   Vector index ${name} warning: ${err.message}`);
      }
    }
  }

  console.log('   Index setup complete');
}

async function createDatabaseSchemaNodes(
  graph: any,
  items: ContextItem[]
): Promise<Map<string, string>> {
  console.log('📁 Creating DatabaseSchema nodes...');

  const schemaMap = new Map<string, string>(); // "database.schema" -> uid

  for (const item of items) {
    const content = item.content as SchemaMetadataContent;
    const schemaKey = `${content.database}.${content.schema}`;

    // MERGE node (create if not exists)
    const query = `
      MERGE (s:DatabaseSchema {name: $name})
      SET s.database = $database,
          s.schema = $schema,
          s.tableCount = $tableCount,
          s.viewCount = $viewCount,
          s.uid = $uid
      RETURN s.name
    `;

    try {
      await graph.query(query, {
        params: {
          name: schemaKey,
          database: content.database || '',
          schema: content.schema || '',
          tableCount: content.tableCount || 0,
          viewCount: content.viewCount || 0,
          uid: item.uid,
        },
      });
    } catch (err: any) {
      console.error(`   Error creating schema ${schemaKey}:`, err.message);
    }

    schemaMap.set(schemaKey, item.uid);
  }

  console.log(`   Created ${schemaMap.size} DatabaseSchema nodes`);
  return schemaMap;
}

async function createTableNodes(
  graph: any,
  metadataItems: ContextItem[],
  descriptionItems: ContextItem[]
): Promise<Map<string, { uid: string; columns: any[] }>> {
  console.log('📊 Creating Table nodes with embeddings...');

  // Build description lookup
  const descriptionMap = new Map<string, string>();
  for (const item of descriptionItems) {
    const content = item.content as TableDescriptionContent;
    const key = `${content.database}.${content.schema}.${content.tableName}`;
    descriptionMap.set(key, content.description);
  }

  // Collect all descriptions for batch embedding
  const tableDescriptions: { tableKey: string; description: string }[] = [];
  for (const item of metadataItems) {
    const content = item.content as TableMetadataContent;
    const tableKey = `${content.database}.${content.schema}.${content.name}`;
    const description = descriptionMap.get(tableKey) || '';
    tableDescriptions.push({ tableKey, description });
  }

  // Generate embeddings in batch
  console.log(`   Generating embeddings for ${tableDescriptions.length} table descriptions...`);
  const descriptions = tableDescriptions.map((t) => t.description);
  const embeddings = await generateEmbeddings(descriptions);

  // Build embedding lookup
  const embeddingMap = new Map<string, number[]>();
  for (let i = 0; i < tableDescriptions.length; i++) {
    embeddingMap.set(tableDescriptions[i].tableKey, embeddings[i]);
  }
  console.log(`   Generated ${embeddings.filter((e) => e.some((v) => v !== 0)).length} non-zero embeddings`);

  const tableMap = new Map<string, { uid: string; columns: any[] }>();

  for (const item of metadataItems) {
    const content = item.content as TableMetadataContent;
    const tableKey = `${content.database}.${content.schema}.${content.name}`;
    const schemaKey = `${content.database}.${content.schema}`;
    const description = descriptionMap.get(tableKey) || '';
    const embedding = embeddingMap.get(tableKey) || [];

    // MERGE table node - use fullName as unique key, include embedding
    const query = `
      MERGE (t:Table {fullName: $fullName})
      SET t.name = $name,
          t.database = $database,
          t.schema = $schema,
          t.type = $type,
          t.rowCount = $rowCount,
          t.columnCount = $columnCount,
          t.description = $description,
          t.descriptionEmbedding = vecf32($embedding),
          t.uid = $uid
      RETURN t.name
    `;

    try {
      await graph.query(query, {
        params: {
          name: content.name,
          database: content.database || '',
          schema: content.schema || '',
          fullName: tableKey,
          type: content.type || 'table',
          embedding: embedding,
          rowCount: content.rowCount || 0,
          columnCount: content.columns?.length || 0,
          description: description,
          uid: item.uid,
        },
      });

      // Link table to schema
      const linkQuery = `
        MATCH (s:DatabaseSchema {name: $schemaName})
        MATCH (t:Table {fullName: $fullName})
        MERGE (s)-[:CONTAINS]->(t)
      `;

      await graph.query(linkQuery, {
        params: {
          schemaName: schemaKey,
          fullName: tableKey,
        },
      });

    } catch (err: any) {
      console.error(`   Error creating table ${content.name}:`, err.message);
    }

    tableMap.set(tableKey, {
      uid: item.uid,
      columns: content.columns || [],
    });
  }

  console.log(`   Created ${tableMap.size} Table nodes`);
  return tableMap;
}

async function createColumnNodes(
  graph: any,
  tableMap: Map<string, { uid: string; columns: any[] }>,
  descriptionItems: ContextItem[],
  sampleItems: ContextItem[]
): Promise<number> {
  console.log('📋 Creating Column nodes with embeddings...');

  // Build description lookup
  const descriptionMap = new Map<string, string>();
  for (const item of descriptionItems) {
    const content = item.content as ColumnDescriptionContent;
    const key = `${content.database}.${content.schema}.${content.tableName}.${content.columnName}`;
    descriptionMap.set(key, content.description);
  }

  // Build samples lookup
  const samplesMap = new Map<string, string[]>();
  for (const item of sampleItems) {
    const content = item.content as ColumnSamplesContent;
    // Handle both formats - some have database/schema, some don't
    const dataPath = item.data_path || [];
    const database = content.database || dataPath[1] || '';
    const schema = content.schema || dataPath[2] || '';
    const key = `${database}.${schema}.${content.tableName}.${content.columnName}`;
    samplesMap.set(key, content.values || []);
  }

  // Collect all column descriptions for batch embedding
  const columnDescriptions: { columnKey: string; description: string }[] = [];
  for (const [tableKey, tableInfo] of tableMap) {
    for (const col of tableInfo.columns) {
      const columnKey = `${tableKey}.${col.name}`;
      const description = descriptionMap.get(columnKey) || '';
      columnDescriptions.push({ columnKey, description });
    }
  }

  // Generate embeddings in batches (API limit is ~2048 inputs per request)
  console.log(`   Generating embeddings for ${columnDescriptions.length} column descriptions...`);
  const BATCH_SIZE = 100;
  const embeddingMap = new Map<string, number[]>();
  
  for (let i = 0; i < columnDescriptions.length; i += BATCH_SIZE) {
    const batch = columnDescriptions.slice(i, i + BATCH_SIZE);
    const descriptions = batch.map((c) => c.description);
    const embeddings = await generateEmbeddings(descriptions);
    
    for (let j = 0; j < batch.length; j++) {
      embeddingMap.set(batch[j].columnKey, embeddings[j]);
    }
  }
  console.log(`   Generated ${[...embeddingMap.values()].filter((e) => e.some((v) => v !== 0)).length} non-zero embeddings`);

  let columnCount = 0;

  for (const [tableKey, tableInfo] of tableMap) {
    const [database, schema, tableName] = tableKey.split('.');

    for (const col of tableInfo.columns) {
      const columnKey = `${tableKey}.${col.name}`;
      const description = descriptionMap.get(columnKey) || '';
      const embedding = embeddingMap.get(columnKey) || [];

      // MERGE column node with embedding
      const query = `
        MERGE (c:Column {fullName: $fullName})
        SET c.name = $name,
            c.database = $database,
            c.schema = $schema,
            c.tableName = $tableName,
            c.dataType = $dataType,
            c.isNullable = $isNullable,
            c.isPrimaryKey = $isPrimaryKey,
            c.description = $description,
            c.descriptionEmbedding = vecf32($embedding)
        RETURN c.name
      `;

      try {
        await graph.query(query, {
          params: {
            fullName: columnKey,
            name: col.name,
            database: database,
            schema: schema,
            tableName: tableName,
            dataType: col.dataType || 'UNKNOWN',
            embedding: embedding,
            isNullable: col.nullable !== false,
            isPrimaryKey: col.isPrimaryKey || false,
            description: description,
          },
        });

        // Create HAS_COLUMN relationship
        const relQuery = `
          MATCH (t:Table {fullName: $tableFullName})
          MATCH (c:Column {fullName: $columnFullName})
          MERGE (t)-[:HAS_COLUMN]->(c)
        `;

        await graph.query(relQuery, {
          params: {
            tableFullName: tableKey,
            columnFullName: columnKey,
          },
        });

        columnCount++;
      } catch (err: any) {
        console.error(`   Error creating column ${col.name}:`, err.message);
      }
    }
  }

  console.log(`   Created ${columnCount} Column nodes with HAS_COLUMN relationships`);
  return columnCount;
}

async function createTableRelationships(
  graph: any,
  relationItems: ContextItem[]
): Promise<number> {
  console.log('🔗 Creating JOINS_WITH relationships between tables...');

  // Aggregate relationships by table pair to combine all column joins
  // Key: "sourceTable|targetTable", Value: { columns: [{source, target, count}], totalCount }
  const tableRelations = new Map<string, {
    sourceTableKey: string;
    targetTableKey: string;
    joinColumns: Array<{ sourceColumn: string; targetColumn: string; occurrenceCount: number }>;
    totalOccurrenceCount: number;
    analyzedAt: string;
  }>();

  for (const item of relationItems) {
    const content = item.content as ColumnRelationsContent;
    const dataPath = item.data_path || [];
    
    // Extract database/schema from data_path: [connectionId, database, schema, table, column]
    const database = dataPath[1] || '';
    const schema = dataPath[2] || '';
    const sourceTable = content.table_name;
    const sourceColumn = content.column_name;
    const sourceTableKey = `${database}.${schema}.${sourceTable}`;

    for (const join of content.joinable_with || []) {
      const targetTable = join.table_name;
      const targetColumn = join.column_name;
      const targetTableKey = `${database}.${schema}.${targetTable}`;

      // Skip self-joins on same table
      if (sourceTableKey === targetTableKey) {
        continue;
      }

      // Create a consistent key (alphabetically ordered to avoid duplicates)
      const relationKey = sourceTableKey < targetTableKey 
        ? `${sourceTableKey}|${targetTableKey}`
        : `${targetTableKey}|${sourceTableKey}`;

      // Determine direction based on alphabetical order
      const isForward = sourceTableKey < targetTableKey;
      const normalizedSource = isForward ? sourceTableKey : targetTableKey;
      const normalizedTarget = isForward ? targetTableKey : sourceTableKey;
      const normalizedSourceCol = isForward ? sourceColumn : targetColumn;
      const normalizedTargetCol = isForward ? targetColumn : sourceColumn;

      if (!tableRelations.has(relationKey)) {
        tableRelations.set(relationKey, {
          sourceTableKey: normalizedSource,
          targetTableKey: normalizedTarget,
          joinColumns: [],
          totalOccurrenceCount: 0,
          analyzedAt: content.analyzed_at || '',
        });
      }

      const rel = tableRelations.get(relationKey)!;
      
      // Check if this column pair already exists
      const existingJoin = rel.joinColumns.find(
        j => j.sourceColumn === normalizedSourceCol && j.targetColumn === normalizedTargetCol
      );
      
      if (existingJoin) {
        // Add to existing occurrence count
        existingJoin.occurrenceCount += join.occurrence_count || 0;
      } else {
        rel.joinColumns.push({
          sourceColumn: normalizedSourceCol,
          targetColumn: normalizedTargetCol,
          occurrenceCount: join.occurrence_count || 0,
        });
      }
      rel.totalOccurrenceCount += join.occurrence_count || 0;
    }
  }

  let relationshipCount = 0;
  let skippedCount = 0;

  for (const rel of tableRelations.values()) {
    // Format join columns as array of "sourceCol=targetCol" strings for easy reading
    const joinColumnPairs = rel.joinColumns.map(
      j => `${j.sourceColumn}=${j.targetColumn}`
    );

    // Create JOINS_WITH relationship between tables with join column info
    const query = `
      MATCH (source:Table {fullName: $sourceFullName})
      MATCH (target:Table {fullName: $targetFullName})
      MERGE (source)-[r:JOINS_WITH]->(target)
      SET r.joinColumns = $joinColumns,
          r.totalOccurrenceCount = $totalOccurrenceCount,
          r.analyzedAt = $analyzedAt
      RETURN type(r)
    `;

    try {
      const result = await graph.query(query, {
        params: {
          sourceFullName: rel.sourceTableKey,
          targetFullName: rel.targetTableKey,
          joinColumns: joinColumnPairs,
          totalOccurrenceCount: rel.totalOccurrenceCount,
          analyzedAt: rel.analyzedAt,
        },
      });

      if (result?.data?.length > 0) {
        relationshipCount++;
      } else {
        skippedCount++;
      }
    } catch (err: any) {
      skippedCount++;
    }
  }

  console.log(`   Created ${relationshipCount} JOINS_WITH relationships between tables`);
  console.log(`   Total unique table pairs with joins: ${tableRelations.size}`);
  if (skippedCount > 0) {
    console.log(`   Skipped ${skippedCount} relationships (tables not found in graph)`);
  }
  return relationshipCount;
}

// Text data types in Snowflake (case-insensitive matching)
const TEXT_DATA_TYPES = [
  'VARCHAR',
  'STRING',
  'TEXT',
  'CHAR',
  'NVARCHAR',
  'NCHAR',
  'CHARACTER',
];

/**
 * Check if a data type is a text/string type
 */
function isTextDataType(dataType: string): boolean {
  const upperType = dataType.toUpperCase();
  return TEXT_DATA_TYPES.some((t) => upperType.includes(t));
}

/**
 * Check if a description contains exclusion keywords
 */
function hasExclusionKeyword(description: string): boolean {
  const lowerDesc = description.toLowerCase();
  const exclusionKeywords = ['identifier'];//['unique', 'name', 'id', 'identifier'];
  return exclusionKeywords.some((keyword) => lowerDesc.includes(keyword));
}

async function createSampleValueNodes(
  graph: any,
  tableMap: Map<string, { uid: string; columns: any[] }>,
  columnDescriptionItems: ContextItem[],
  sampleItems: ContextItem[]
): Promise<number> {
  console.log('📝 Creating SampleValue nodes for TEXT columns...');

  // Build column description lookup: "database.schema.table.column" -> description
  const descriptionMap = new Map<string, string>();
  for (const item of columnDescriptionItems) {
    const content = item.content as ColumnDescriptionContent;
    const key = `${content.database}.${content.schema}.${content.tableName}.${content.columnName}`;
    descriptionMap.set(key, content.description || '');
  }

  // Build column dataType lookup from table metadata: "database.schema.table.column" -> dataType
  const dataTypeMap = new Map<string, string>();
  for (const [tableKey, tableInfo] of tableMap) {
    for (const col of tableInfo.columns) {
      const columnKey = `${tableKey}.${col.name}`;
      dataTypeMap.set(columnKey, col.dataType || '');
    }
  }

  let sampleValueCount = 0;
  let skippedColumns = 0;
  let skippedByType = 0;
  let skippedByDescription = 0;
  let skippedNumericValues = 0;

  for (const item of sampleItems) {
    const content = item.content as ColumnSamplesContent;
    const dataPath = item.data_path || [];

    // Extract database/schema from data_path: [connectionId, database, schema, table, column]
    const database = content.database || dataPath[1] || '';
    const schema = content.schema || dataPath[2] || '';
    const tableName = content.tableName;
    const columnName = content.columnName;
    const columnKey = `${database}.${schema}.${tableName}.${columnName}`;

    // Check if column is TEXT type
    const dataType = dataTypeMap.get(columnKey) || '';
    if (!isTextDataType(dataType)) {
      skippedByType++;
      continue;
    }

    // Check if column description contains exclusion keywords
    const description = descriptionMap.get(columnKey) || '';
    if (hasExclusionKeyword(description)) {
      skippedByDescription++;
      continue;
    }

    // Get sample values
    const values = content.values || [];
    if (values.length === 0) {
      skippedColumns++;
      continue;
    }

    // Create SampleValue nodes and HAS_SAMPLE relationships
    for (const value of values) {
      // Skip empty or null values
      if (!value || value.trim() === '' || value.toLowerCase() === 'null') {
        continue;
      }

      // Skip purely numeric values (they're not real text values)
      if (/^-?\d+\.?\d*$/.test(value.trim())) {
        skippedNumericValues++;
        continue;
      }

      // Create a unique ID for this sample value (column + value hash)
      // Using a combination that ensures uniqueness per column
      const sampleValueKey = `${columnKey}:${value}`;

      const query = `
        MATCH (c:Column {fullName: $columnFullName})
        MERGE (sv:SampleValue {key: $sampleValueKey})
        SET sv.name = $value,
            sv.value = $value,
            sv.columnFullName = $columnFullName
        MERGE (c)-[:HAS_SAMPLE]->(sv)
        RETURN sv.key
      `;

      try {
        const result = await graph.query(query, {
          params: {
            columnFullName: columnKey,
            sampleValueKey: sampleValueKey,
            value: value,
          },
        });

        if (result?.data?.length > 0) {
          sampleValueCount++;
        }
      } catch (err: any) {
        // Column might not exist
        skippedColumns++;
      }
    }
  }

  console.log(`   Created ${sampleValueCount} SampleValue nodes with HAS_SAMPLE relationships`);
  console.log(`   Skipped ${skippedByType} columns (non-TEXT data types)`);
  console.log(`   Skipped ${skippedByDescription} columns (description contains unique/name/id/identifier)`);
  if (skippedNumericValues > 0) {
    console.log(`   Skipped ${skippedNumericValues} values (purely numeric)`);
  }
  if (skippedColumns > 0) {
    console.log(`   Skipped ${skippedColumns} columns (empty values or column not in graph)`);
  }
  return sampleValueCount;
}

/**
 * Create Query nodes and SELECTS_ON relationships to tables
 * A query selects on a table if the table name appears in the query text
 */
async function createQueryNodes(
  graph: any,
  queries: QueryRow[],
  tableMap: Map<string, { uid: string; columns: any[] }>
): Promise<{ queryCount: number; relationshipCount: number }> {
  console.log('📝 Creating Query nodes...');

  // Build multiple lookup patterns for table matching:
  // 1. Full qualified: "database.schema.table" -> fullName
  // 2. Schema.table: "schema.table" -> fullName  
  // 3. Just table name: "table" -> fullName
  const tablePatterns = new Map<string, string>(); // pattern (lowercase) -> fullName
  
  for (const [fullName] of tableMap) {
    const parts = fullName.split('.');
    if (parts.length >= 3) {
      const [database, schema, tableName] = parts;
      // Add all patterns for matching
      tablePatterns.set(fullName.toLowerCase(), fullName); // database.schema.table
      tablePatterns.set(`${schema}.${tableName}`.toLowerCase(), fullName); // schema.table
      tablePatterns.set(tableName.toLowerCase(), fullName); // just table
    } else if (parts.length === 2) {
      const [schema, tableName] = parts;
      tablePatterns.set(fullName.toLowerCase(), fullName);
      tablePatterns.set(tableName.toLowerCase(), fullName);
    } else {
      tablePatterns.set(fullName.toLowerCase(), fullName);
    }
  }

  console.log(`   Built ${tablePatterns.size} table patterns for matching`);

  let queryCount = 0;
  let relationshipCount = 0;
  let queriesWithMatches = 0;

  for (const queryRow of queries) {
    // Truncate query for display (first 200 chars)
    const queryPreview = queryRow.query.length > 200 
      ? queryRow.query.substring(0, 200) + '...' 
      : queryRow.query;

    // Create Query node
    const createQueryQuery = `
      MERGE (q:Query {uid: $uid})
      SET q.queryText = $queryText,
          q.queryPreview = $queryPreview,
          q.createdAt = $createdAt
      RETURN q.uid
    `;

    try {
      await graph.query(createQueryQuery, {
        params: {
          uid: queryRow.uid,
          queryText: queryRow.query,
          queryPreview: queryPreview,
          createdAt: queryRow.created_at,
        },
      });
      queryCount++;

      // Find tables referenced in the query (simple text search)
      const queryText = queryRow.query;
      const matchedTables = new Set<string>(); // Use Set to avoid duplicates

      for (const [pattern, fullName] of tablePatterns) {
        // Check if pattern appears in query (case-insensitive)
        // Use word boundary matching to avoid partial matches
        const regex = new RegExp(`\\b${escapeRegex(pattern)}\\b`, 'i');
        if (regex.test(queryText)) {
          matchedTables.add(fullName);
        }
      }

      // Log matches for debugging
      if (matchedTables.size > 0) {
        queriesWithMatches++;
        if (queriesWithMatches <= 5) {
          console.log(`   Query ${queryRow.uid.substring(0, 8)} matches ${matchedTables.size} tables: ${[...matchedTables].map(t => t.split('.').pop()).join(', ')}`);
        }
      }

      // Create SELECTS_ON relationships to tables
      for (const tableFullName of matchedTables) {
        const linkQuery = `
          MATCH (q:Query {uid: $queryUid})
          MATCH (t:Table {fullName: $tableFullName})
          MERGE (q)-[r:SELECTS_ON]->(t)
          RETURN type(r)
        `;

        try {
          const result = await graph.query(linkQuery, {
            params: {
              queryUid: queryRow.uid,
              tableFullName: tableFullName,
            },
          });

          if (result?.data?.length > 0) {
            relationshipCount++;
          }
        } catch (err: any) {
          // Table might not exist in graph - silently skip
        }
      }
    } catch (err: any) {
      console.error(`   Error creating query ${queryRow.uid.substring(0, 8)}:`, err.message);
    }
  }

  console.log(`   Created ${queryCount} Query nodes`);
  console.log(`   Queries with table matches: ${queriesWithMatches}/${queryCount}`);
  console.log(`   Created ${relationshipCount} SELECTS_ON relationships to tables`);
  return { queryCount, relationshipCount };
}

/**
 * Escape special regex characters in a string
 */
function escapeRegex(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// =============================================================================
// Synonym Generation
// =============================================================================

/**
 * Create Synonym nodes and AKA relationships to tables
 * For each table, generates synonyms using GPT OSS 20B based on:
 * - Table description
 * - Columns (CSV format)
 * - Sample data (CSV format)
 */
async function createSynonymNodes(
  graph: any,
  tableMap: Map<string, { uid: string; columns: any[] }>,
  tableDescriptionItems: ContextItem[],
  tableSampleItems: ContextItem[]
): Promise<{ synonymCount: number; relationshipCount: number }> {
  console.log('🏷️  Generating Synonym nodes for tables using GPT OSS 20B...');

  // Build description lookup: "database.schema.table" -> description
  const descriptionMap = new Map<string, string>();
  for (const item of tableDescriptionItems) {
    const content = item.content as TableDescriptionContent;
    const key = `${content.database}.${content.schema}.${content.tableName}`;
    descriptionMap.set(key, content.description || '');
  }

  // Build samples lookup: "database.schema.table" -> rows[]
  const samplesMap = new Map<string, Record<string, any>[]>();
  for (const item of tableSampleItems) {
    const content = item.content as TableSamplesContent;
    const key = `${content.database}.${content.schema}.${content.tableName}`;
    samplesMap.set(key, content.rows || []);
  }

  let synonymCount = 0;
  let relationshipCount = 0;
  let tablesProcessed = 0;

  const totalTables = tableMap.size;
  console.log(`   Processing ${totalTables} tables for synonym generation...`);

  for (const [tableKey, tableInfo] of tableMap) {
    tablesProcessed++;
    const tableName = tableKey.split('.').pop() || tableKey;
    
    // Get table data
    const description = descriptionMap.get(tableKey) || '';
    const columns = tableInfo.columns || [];
    const sampleRows = samplesMap.get(tableKey) || [];

    // Progress logging
    if (tablesProcessed % 10 === 0 || tablesProcessed === totalTables) {
      console.log(`   Progress: ${tablesProcessed}/${totalTables} tables...`);
    }

    // Generate synonyms using GPT
    const synonyms = await generateTableSynonyms({
      tableName,
      description,
      columnsCSV: columnsToCSV(columns),
      sampleRowsCSV: sampleRowsToCSV(sampleRows),
    });

    if (synonyms.length === 0) {
      console.log(`   ⚠️  No synonyms generated for ${tableName}`);
      continue;
    }

    // Create Synonym nodes and AKA relationships
    for (const synonym of synonyms) {
      // Create unique key for this synonym (per table)
      const synonymKey = `${tableKey}:${synonym.toLowerCase().replace(/\s+/g, '_')}`;

      const query = `
        MATCH (t:Table {fullName: $tableFullName})
        MERGE (s:Synonym {key: $synonymKey})
        SET s.name = $synonymName,
            s.value = $synonymValue,
            s.tableFullName = $tableFullName
        MERGE (t)-[:AKA]->(s)
        RETURN s.key
      `;

      try {
        const result = await graph.query(query, {
          params: {
            tableFullName: tableKey,
            synonymKey: synonymKey,
            synonymName: synonym,
            synonymValue: synonym,
          },
        });

        if (result?.data?.length > 0) {
          synonymCount++;
          relationshipCount++;
        }
      } catch (err: any) {
        console.error(`   Error creating synonym "${synonym}" for ${tableName}:`, err.message);
      }
    }
  }

  console.log(`   Created ${synonymCount} Synonym nodes with AKA relationships`);
  console.log(`   Tables processed: ${tablesProcessed}`);
  return { synonymCount, relationshipCount };
}

// =============================================================================
// Main
// =============================================================================

async function main(): Promise<void> {
  console.log('🚀 FalkorDB Context Items Migration POC');
  console.log('========================================');
  console.log(`   Organization: ${CONFIG.orgId}`);
  console.log(`   ClickHouse: ${CONFIG.clickhouse.host}/${CONFIG.clickhouse.database}`);
  console.log(`   FalkorDB: ${CONFIG.falkordb.host}:${CONFIG.falkordb.port}`);
  console.log(`   Graph: ${CONFIG.graphName}`);
  console.log('');

  // 1. Fetch all relevant context items from ClickHouse
  const contextTypes = [
    'snowflake_schema_metadata',
    'snowflake_table_metadata',
    'snowflake_view_metadata',
    'snowflake_table_description',
    'snowflake_column_description',
    'snowflake_column_samples',
    'snowflake_table_samples',
    'column_relations',
  ];

  const allItems = await fetchContextItems(contextTypes);

  if (allItems.length === 0) {
    console.log('⚠️  No context items found. Make sure:');
    console.log('   1. ClickHouse is running on localhost:8123');
    console.log(`   2. Context items exist for org "${CONFIG.orgId}"`);
    console.log('   3. Schema analysis workflows have been run');
    return;
  }

  // Group items by type
  const itemsByType = new Map<string, ContextItem[]>();
  for (const item of allItems) {
    const existing = itemsByType.get(item.context_type) || [];
    existing.push(item);
    itemsByType.set(item.context_type, existing);
  }

  console.log('\n📊 Context items by type:');
  for (const [type, items] of itemsByType) {
    console.log(`   ${type}: ${items.length}`);
  }
  console.log('');

  // 2. Connect to FalkorDB
  console.log('🔌 Connecting to FalkorDB...');
  const falkorClient = await FalkorDB.connect({
    socket: {
      host: CONFIG.falkordb.host,
      port: CONFIG.falkordb.port,
    },
  });

  const graph = falkorClient.selectGraph(CONFIG.graphName);
  console.log(`   Connected to graph: ${CONFIG.graphName}`);
  console.log('');

  try {
    // 3. Create graph schema (indexes)
    await createGraphSchema(graph);
    console.log('');

    // 4. Create DatabaseSchema nodes
    const schemaItems = itemsByType.get('snowflake_schema_metadata') || [];
    await createDatabaseSchemaNodes(graph, schemaItems);
    console.log('');

    // 5. Create Table nodes (from metadata + descriptions)
    const tableMetadataItems = [
      ...(itemsByType.get('snowflake_table_metadata') || []),
      ...(itemsByType.get('snowflake_view_metadata') || []),
    ];
    const tableDescriptionItems = itemsByType.get('snowflake_table_description') || [];
    const tableMap = await createTableNodes(graph, tableMetadataItems, tableDescriptionItems);
    console.log('');

    // 6. Create Column nodes and HAS_COLUMN relationships
    const columnDescriptionItems = itemsByType.get('snowflake_column_description') || [];
    const columnSampleItems = itemsByType.get('snowflake_column_samples') || [];
    await createColumnNodes(graph, tableMap, columnDescriptionItems, columnSampleItems);
    console.log('');

    // 7. Create JOINS_WITH relationships between tables
    const columnRelationItems = itemsByType.get('column_relations') || [];
    await createTableRelationships(graph, columnRelationItems);
    console.log('');

    // 8. Create SampleValue nodes for TEXT columns
    await createSampleValueNodes(graph, tableMap, columnDescriptionItems, columnSampleItems);
    console.log('');

    // 9. Fetch and create Query nodes
    const queries = await fetchQueries();
    if (queries.length > 0) {
      await createQueryNodes(graph, queries, tableMap);
      console.log('');
    } else {
      console.log('⚠️  No queries found in ClickHouse queries table');
      console.log('');
    }

    // 10. Generate and create Synonym nodes for tables
    const tableSampleItems = itemsByType.get('snowflake_table_samples') || [];
    await createSynonymNodes(graph, tableMap, tableDescriptionItems, tableSampleItems);
    console.log('');

    // 11. Summary
    console.log('✅ Migration complete!');
    console.log('');
    console.log('📈 Graph summary:');

    // Query counts - FalkorDB returns results as { data: [{field: value}], ... }
    const getCount = (result: any, fieldName: string): number => {
      try {
        // FalkorDB result structure: { data: [{fieldName: value}], ... }
        const firstRow = result?.data?.[0];
        if (firstRow && typeof firstRow === 'object') {
          const value = firstRow[fieldName];
          if (value !== undefined) {
            return Number(value) || 0;
          }
        }
        return 0;
      } catch {
        return 0;
      }
    };

    const schemaCountResult = await graph.query('MATCH (s:DatabaseSchema) RETURN count(s)');
    const tableCountResult = await graph.query('MATCH (t:Table) RETURN count(t)');
    const columnCountResult = await graph.query('MATCH (c:Column) RETURN count(c)');
    const sampleValueCountResult = await graph.query('MATCH (sv:SampleValue) RETURN count(sv)');
    const synonymCountResult = await graph.query('MATCH (syn:Synonym) RETURN count(syn)');
    const queryCountResult = await graph.query('MATCH (q:Query) RETURN count(q)');
    const relCountResult = await graph.query('MATCH ()-[r]->() RETURN count(r)');

    const joinsCountResult = await graph.query('MATCH (:Table)-[r:JOINS_WITH]->(:Table) RETURN count(r)');
    const hasSampleCountResult = await graph.query('MATCH (:Column)-[r:HAS_SAMPLE]->(:SampleValue) RETURN count(r)');
    const selectsOnCountResult = await graph.query('MATCH (:Query)-[r:SELECTS_ON]->(:Table) RETURN count(r)');
    const akaCountResult = await graph.query('MATCH (:Table)-[r:AKA]->(:Synonym) RETURN count(r)');

    console.log(`   DatabaseSchema nodes: ${getCount(schemaCountResult, 'count(s)')}`);
    console.log(`   Table nodes: ${getCount(tableCountResult, 'count(t)')}`);
    console.log(`   Column nodes: ${getCount(columnCountResult, 'count(c)')}`);
    console.log(`   SampleValue nodes: ${getCount(sampleValueCountResult, 'count(sv)')}`);
    console.log(`   Synonym nodes: ${getCount(synonymCountResult, 'count(syn)')}`);
    console.log(`   Query nodes: ${getCount(queryCountResult, 'count(q)')}`);
    console.log(`   Total relationships: ${getCount(relCountResult, 'count(r)')}`);
    console.log(`     - Table JOINS_WITH: ${getCount(joinsCountResult, 'count(r)')}`);
    console.log(`     - Column HAS_SAMPLE: ${getCount(hasSampleCountResult, 'count(r)')}`);
    console.log(`     - Query SELECTS_ON: ${getCount(selectsOnCountResult, 'count(r)')}`);
    console.log(`     - Table AKA (synonyms): ${getCount(akaCountResult, 'count(r)')}`);
    console.log('');

    console.log('🔍 Sample queries to explore the graph:');
    console.log('   redis-cli');
    console.log(`   GRAPH.QUERY ${CONFIG.graphName} "MATCH (t:Table) RETURN t.name LIMIT 5"`);
    console.log(`   GRAPH.QUERY ${CONFIG.graphName} "MATCH (t:Table)-[:HAS_COLUMN]->(c) RETURN t.name, c.name LIMIT 10"`);
    console.log(`   GRAPH.QUERY ${CONFIG.graphName} "MATCH (t1:Table)-[r:JOINS_WITH]->(t2:Table) RETURN t1.name, t2.name, r.joinColumns, r.totalOccurrenceCount LIMIT 10"`);
    console.log(`   GRAPH.QUERY ${CONFIG.graphName} "MATCH (c:Column)-[:HAS_SAMPLE]->(sv:SampleValue) RETURN c.name, sv.value LIMIT 10"`);
    console.log(`   GRAPH.QUERY ${CONFIG.graphName} "MATCH (q:Query)-[:SELECTS_ON]->(t:Table) RETURN q.queryPreview, t.name LIMIT 10"`);
    console.log(`   GRAPH.QUERY ${CONFIG.graphName} "MATCH (t:Table)-[:AKA]->(s:Synonym) RETURN t.name, s.value LIMIT 10"`);
  } finally {
    await falkorClient.close();
  }
}

main().catch((error) => {
  console.error('❌ Migration failed:', error);
  process.exit(1);
});
