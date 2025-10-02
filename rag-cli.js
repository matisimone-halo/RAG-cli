import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { FaissStore } from "@langchain/community/vectorstores/faiss";
import { createStuffDocumentsChain } from "langchain/chains/combine_documents";
import { createRetrievalChain } from "langchain/chains/retrieval";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { Document } from "@langchain/core/documents";
import { Command } from 'commander';
import * as path from 'path';
import * as fs from 'fs';
import * as dotenv from 'dotenv';
import chalk from 'chalk';

// Local data import
import data  from './data.js';

dotenv.config();
const program = new Command();

// creates a folder in the current working directory
// to store the FAISS index files
const VECTOR_STORE_PATH = path.join(process.cwd(), "faiss_index");

// --- LLM and Embeddings Setup ---
// Ensure you have set the GOOGLE_API_KEY in your .env file
// with the appropriate API key for Google Generative AI.
const embeddings = new GoogleGenerativeAIEmbeddings({
    model: "embedding-001",
    apiKey: process.env.GOOGLE_API_KEY,
});

const llm = new ChatGoogleGenerativeAI({
    model: "gemini-2.5-flash",
    apiKey: process.env.GOOGLE_API_KEY,
    temperature: 0.7,
});

// --- RAG Functions for In-Memory Data ---

/**
 * Loads the data, transforms it into LangChain Documents,
 * chunks, embeds, and saves the vector store.
 */
async function indexData() {

    try {
        console.log(chalk.blue.bold("\nStarting index process for Data..."));

        // 1. Transform Data into LangChain Documents
        const docs = data.map(item =>
            new Document({
                pageContent: item.plot,
                metadata: {
                    id: item.id,
                    source: item.movie,
                }
            })
        );

        console.log(chalk.yellow(`Loaded ${docs.length} movie data entries.`));

        // 2. Split Documents
        const textSplitter = new RecursiveCharacterTextSplitter({
            chunkSize: 1000,
            chunkOverlap: 200,
        });
        const chunks = await textSplitter.splitDocuments(docs);

        console.log(chalk.yellow(`Split documents into ${chunks.length} total chunks.`));

        // 3. Create & Save Vector Store
        console.log(chalk.blue.bold("Generating embeddings and creating Faiss store..."));
        const vectorStore = await FaissStore.fromDocuments(chunks, embeddings);

        if (!fs.existsSync(VECTOR_STORE_PATH)) {
            fs.mkdirSync(VECTOR_STORE_PATH, { recursive: true });
        }
        await vectorStore.save(VECTOR_STORE_PATH);

        console.log(chalk.green.bold(`\n✅ Success! Index saved to: ${VECTOR_STORE_PATH}`));

    } catch (error) {
        // Updated error output
        console.error(chalk.red.bold("\n❌ Indexing failed:"), chalk.red(error.message));
    }
}

/**
 * Queries the RAG system with a user question using the saved index.
 * @param {string} userQuestion - The question.
 */
async function queryRag(userQuestion) {
    if (!fs.existsSync(VECTOR_STORE_PATH)) {
        // Updated error output
        console.error(chalk.red.bold(`\n❌ Error: Vector store not found at ${VECTOR_STORE_PATH}.`));
        console.error(chalk.yellow("Please run the indexing command first: node rag_cli.js index"));
        return;
    }

    try {
        console.log(chalk.blue(`\nLoading vector store from: ${VECTOR_STORE_PATH}`));
        const vectorStore = await FaissStore.load(VECTOR_STORE_PATH, embeddings);

        // 2. Define the RAG Prompt Template
        const prompt = ChatPromptTemplate.fromMessages([
            ["system", "You are a movie expert. Answer the user's question based ONLY on the following context: {context}. **Synthesize and cross-reference information** from the provided context to form a complete, enthusiastic answer. If the exact answer is not in the context, state that the specific detail is not available, but mention the movie titles you found."],
            ["human", "{input}"],
        ]);

        // 3. Create the Chains
        const combineDocsChain = await createStuffDocumentsChain({ llm, prompt });
        const retrievalChain = await createRetrievalChain({
            retriever: vectorStore.asRetriever({ k: 3 }), // Retrieve 3 chunks
            combineDocsChain,
        });

        console.log(chalk.bgMagenta.bold(`\n🔎 Question: ${userQuestion}`));
        console.log(chalk.gray("...Retrieving context and generating answer..."));

        // 4. Invoke the chain
        const response = await retrievalChain.invoke({
            input: userQuestion,
        });

        console.log(chalk.green.bold("\n---------------------------------------------------"));
        console.log(chalk.bgGreen.white.bold(`🤖 Answer: ${response.answer}`));
        console.log(chalk.green.bold("---------------------------------------------------\n"));

        // Show sources for transparency
        console.log(chalk.cyan.bold("Sources Found:"));
        response.context.forEach((ctx, i) => {
        console.log(chalk.cyan(`- Chunk ${i + 1}: ${ctx.pageContent}`));
        });

    } catch (error) {
        // Updated error output
        console.error(chalk.red.bold("\n❌ Query failed:"), chalk.red(error.message));
    }
}


// --- Commander CLI Setup ---

program
    .name(chalk.green('rag-cli'))
    .description(chalk.green.bold(`
        *****************
        *** RAG - CLI ***
        *****************

        A command line tool to ask questions about "The Matrix Trilogy" movies.`))
    .version('1.0.0');

// Define the 'index' command
program.command('index')
    .description(chalk.cyan('Load the movie data, process, and create the vector index.'))
    .action(() => {
        if (!process.env.GOOGLE_API_KEY) {
            console.error(chalk.red.bold("Please set GOOGLE_API_KEY in your .env file."));
            return;
        }
        indexData();
    });

// Define the 'query' command
program.command('query')
    .description(chalk.cyan('Query the existing vector index with a question.'))
    .argument('<question>', 'The question to ask the RAG system (must be quoted).')
    .action((question) => {
        if (!process.env.GOOGLE_API_KEY) {
            console.error(chalk.red.bold("Please set GOOGLE_API_KEY in your .env file."));
            return;
        }
        queryRag(question);
    });

program.parse(process.argv);