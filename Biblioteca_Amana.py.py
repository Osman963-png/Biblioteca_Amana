# Para executar a aplicação:
# python -m streamlit run app.py --server.fileWatcherType none

import hashlib
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path

import chromadb
import pandas as pd
import psycopg2
import pymupdf
import sqlglot
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from sentence_transformers import SentenceTransformer
from sqlglot import exp

# Carrega variáveis do .env
load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dados_locais"
DATA.mkdir(exist_ok=True)

MODEL_EMBED = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-V2"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
MODEL_GROQ = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

POSTGRESQL_HOST = os.getenv("POSTGRESQL_HOST", "127.0.0.1").strip()
POSTGRESQL_PORT = int(os.getenv("POSTGRESQL_PORT", "5432"))
POSTGRESQL_USER = os.getenv("POSTGRESQL_USER", "postgres").strip()
POSTGRESQL_PASSWORD = os.getenv("POSTGRESQL_PASSWORD", "").strip()
POSTGRESQL_DATABASE = os.getenv("POSTGRESQL_DATABASE", "Biblioteca_Amana").strip()

DB_SQLITE = DATA / "historico.sqlite3"
MAX_CHUNKS = 2000
MAX_ESQUEMA_CHARS = 6000
MAX_CONTEXTO_CHARS = 6500
MAX_HISTORICO_CHARS = 1200
MAX_LINHAS_IA = 20
MAX_LINHAS_TELA = 200

CLASSIFICACOES_ESTANTE = """
Classificação por assunto da estante da Biblioteca Amana:
- FIL: Filosofia
- BUD: Budismo
- HIN: Hinduísmo
- JUD: Judaísmo
- CAB: Cabala
- ISL: Islamismo
- TAO: Taoísmo
- FSH: Feng Shui
- MIT: Mitologia
- SOC: Sociologia
- IDI: Idiomas
- DIC: Dicionário
- FIS: Fisiologia
- ART: Arte
- ARQ: Arquitetura
- MUS: Música
- LIT: Literatura
- POE: Poesia
- GEO: Geografia
""".strip()

MENSAGEM_BOAS_VINDAS = """Olá, bem-vindo à **Biblioteca Amana**! 📚
Como posso ajudar?

Esta é a atual classificação por assunto de nossa estante:
* **FIL** – Filosofia | **BUD** – Budismo | **HIN** – Hinduísmo | **JUD** – Judaísmo | **CAB** – Cabala
* **ISL** – Islamismo | **TAO** – Taoísmo | **FSH** – Feng Shui | **MIT** – Mitologia | **SOC** – Sociologia
* **IDI** – Idiomas | **DIC** – Dicionário | **FIS** – Fisiologia | **ART** – Arte | **ARQ** – Arquitetura
* **MUS** – Música | **LIT** – Literatura | **POE** – Poesia | **GEO** – Geografia

Você pode perguntar sobre livros, autores, assuntos/siglas do acervo no banco de dados ou sobre documentos enviados na barra lateral."""

st.set_page_config(
    page_title="Biblioteca Amana — Assistente IA + RAG + PostgreSQL",
    page_icon="📚",
    layout="wide",
)


# ============================================================
# 1. HISTÓRICO DE CONVERSAS (SQLITE LOCAL)
# ============================================================
def historico_db():
    connection = sqlite3.connect(DB_SQLITE)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS conversas(
            id TEXT PRIMARY KEY,
            titulo TEXT NOT NULL,
            criado_em TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS mensagens(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversa_id TEXT NOT NULL,
            papel TEXT NOT NULL,
            conteudo TEXT NOT NULL,
            criado_em TEXT NOT NULL,
            FOREIGN KEY (conversa_id) REFERENCES conversas(id)
        )
        """
    )
    connection.commit()
    return connection


def nova_conversa() -> str:
    cid = str(uuid.uuid4())
    with historico_db() as c:
        c.execute(
            "INSERT INTO conversas VALUES (?,?,?)",
            (cid, "Nova conversa", datetime.now().isoformat(timespec="seconds")),
        )
    return cid


def listar_conversas():
    with historico_db() as c:
        return c.execute(
            "SELECT id, titulo FROM conversas ORDER BY criado_em DESC"
        ).fetchall()


def mensagens_da_conversa(cid: str):
    with historico_db() as c:
        return [
            {"role": p, "content": t}
            for p, t in c.execute(
                "SELECT papel, conteudo FROM mensagens WHERE conversa_id = ? ORDER BY id",
                (cid,),
            )
        ]


def guardar_mensagem(cid: str, papel: str, conteudo: str):
    with historico_db() as c:
        c.execute(
            "INSERT INTO mensagens(conversa_id, papel, conteudo, criado_em) VALUES (?,?,?,?)",
            (cid, papel, conteudo, datetime.now().isoformat(timespec="seconds")),
        )
        if papel == "user":
            atual = c.execute(
                "SELECT titulo FROM conversas WHERE id=?", (cid,)
            ).fetchone()
            if atual and atual[0] == "Nova conversa":
                c.execute(
                    "UPDATE conversas SET titulo=? WHERE id=?",
                    (conteudo[:55], cid),
                )


# ============================================================
# 2. EMBEDDINGS E CHROMADB (RAG)
# ============================================================
@st.cache_resource
def modelo_embedding():
    return SentenceTransformer(MODEL_EMBED)


@st.cache_resource
def chroma_cliente():
    return chromadb.PersistentClient(path=str(DATA / "chroma"))


def colecao():
    return chroma_cliente().get_or_create_collection(
        name="documentos_biblioteca_amana", embedding_function=None
    )


def dividir_texto(texto: str, tamanho: int = 950, sobreposicao: int = 150) -> list[str]:
    if not texto.strip():
        return []
    return [
        texto[i : i + tamanho].strip()
        for i in range(0, len(texto), tamanho - sobreposicao)
    ]


def partes_arquivo(arquivo):
    nome = Path(arquivo.name).name
    ext = Path(nome).suffix.lower()
    raw = arquivo.getvalue()
    partes = []

    if ext == ".pdf":
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            for numero, pagina in enumerate(pdf, 1):
                texto = pagina.get_text("text", sort=True)
                if texto.strip():
                    partes.append((f"Página {numero}", texto))
    elif ext == ".txt":
        try:
            texto = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            texto = raw.decode("cp1252")
        partes.append(("Texto", texto))
    elif ext in (".csv", ".xlsx"):
        if ext == ".csv":
            tabela = None
            for enc in ("utf-8-sig", "cp1252"):
                try:
                    tabela = pd.read_csv(
                        BytesIO(raw), sep=None, engine="python", encoding=enc
                    )
                    break
                except (UnicodeError, pd.errors.ParserError):
                    continue
            if tabela is None:
                raise ValueError("CSV inválido ou ilegível.")
            abas = {"CSV": tabela}
        else:
            abas = pd.read_excel(BytesIO(raw), sheet_name=None, engine="openpyxl")

        for aba, df in abas.items():
            for inicio in range(0, len(df), 8):
                fim = min(inicio + 8, len(df))
                partes.append(
                    (
                        f"Aba {aba}, linhas {inicio + 1}-{fim}",
                        df.iloc[inicio:fim].to_csv(index=False),
                    )
                )
    else:
        raise ValueError("Tipo de arquivo não permitido. Use PDF, TXT, CSV ou XLSX.")

    return nome, raw, partes


def indexar(arquivo) -> str:
    nome, raw, partes = partes_arquivo(arquivo)
    hash_arquivo = hashlib.sha256(raw).hexdigest()
    conjunto = colecao()

    existente = conjunto.get(where={"arquivo_hash": hash_arquivo}, limit=1)
    if existente and existente.get("ids"):
        return f"'{nome}' já estava indexado anteriormente."

    total_atual = conjunto.count()
    if total_atual >= MAX_CHUNKS:
        return f"Limite máximo de {MAX_CHUNKS} trechos atingido no banco vetorial."

    ids, documentos, metadados = [], [], []
    for origem, texto in partes:
        for idx, trecho in enumerate(dividir_texto(texto)):
            if total_atual + len(ids) >= MAX_CHUNKS:
                break
            ids.append(f"{hash_arquivo[:12]}_{len(ids)}_{idx}")
            documentos.append(trecho)
            metadados.append(
                {
                    "arquivo": nome,
                    "arquivo_hash": hash_arquivo,
                    "origem": origem,
                }
            )

    if not documentos:
        return f"Nenhum texto extraível encontrado em '{nome}'."

    vetores = modelo_embedding().encode(documentos).tolist()
    conjunto.add(
        ids=ids,
        documents=documentos,
        embeddings=vetores,
        metadatas=metadados,
    )
    return f"'{nome}' indexado com sucesso ({len(ids)} trechos)."


def buscar_rag(pergunta: str, k: int = 4) -> str:
    conjunto = colecao()
    if conjunto.count() == 0:
        return ""

    vetor_pergunta = modelo_embedding().encode([pergunta]).tolist()
    res = conjunto.query(
        query_embeddings=vetor_pergunta,
        n_results=min(k, conjunto.count()),
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]

    blocos = []
    for doc, meta in zip(docs, metas):
        fonte = f"{meta.get('arquivo', 'Documento')} ({meta.get('origem', '')})"
        blocos.append(f"[{fonte}]\n{doc}")

    return "\n\n---\n\n".join(blocos)[:MAX_CONTEXTO_CHARS]


# ============================================================
# 3. POSTGRESQL (BIBLIOTECA_AMANA) + VALIDAÇÃO SQL
# ============================================================
def pg_conexao():
    return psycopg2.connect(
        host=POSTGRESQL_HOST,
        port=POSTGRESQL_PORT,
        user=POSTGRESQL_USER,
        password=POSTGRESQL_PASSWORD,
        dbname=POSTGRESQL_DATABASE,
    )


@st.cache_data(ttl=300)
def obter_esquema_postgres() -> str:
    query = """
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'public'
        ORDER BY table_name, ordinal_position
    """
    tabelas: dict[str, list[str]] = {}
    with pg_conexao() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            for tabela, coluna, tipo in cur.fetchall():
                tabelas.setdefault(tabela, []).append(f"{coluna} ({tipo})")

    if not tabelas:
        return "Nenhuma tabela encontrada no schema 'public'."

    linhas = [f"Tabela {t}: {', '.join(cols)}" for t, cols in tabelas.items()]
    return "\n".join(linhas)[:MAX_ESQUEMA_CHARS]


def validar_sql_postgres(sql_raw: str) -> str:
    sql_limpo = re.sub(
        r"^```(?:sql)?\s*|\s*```$", "", sql_raw.strip(), flags=re.IGNORECASE
    ).strip()

    if re.search(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|COPY|EXECUTE)\b",
        sql_limpo,
        re.IGNORECASE,
    ):
        raise ValueError("Apenas consultas SELECT são permitidas por segurança.")

    parsed = sqlglot.parse_one(sql_limpo, read="postgres")
    if not isinstance(parsed, exp.Select):
        raise ValueError("A instrução SQL gerada não é um SELECT válido.")

    if parsed.args.get("limit") is None:
        parsed = parsed.limit(MAX_LINHAS_TELA)

    return parsed.sql(dialect="postgres")


def executar_select_postgres(sql: str) -> pd.DataFrame:
    with pg_conexao() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            colunas = [desc[0] for desc in cur.description] if cur.description else []
            linhas = cur.fetchall()
    return pd.DataFrame(linhas, columns=colunas)


# ============================================================
# 4. ORQUESTRAÇÃO COM GROQ
# ============================================================
def cliente_groq() -> Groq:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY não configurada no arquivo .env.")
    return Groq(api_key=GROQ_API_KEY)


def resumir_historico(mensagens: list[dict]) -> str:
    trechos = []
    total = 0
    for m in reversed(mensagens[-6:]):
        linha = f"{m['role']}: {m['content'][:300]}"
        if total + len(linha) > MAX_HISTORICO_CHARS:
            break
        trechos.append(linha)
        total += len(linha)
    return "\n".join(reversed(trechos))


def planejar_consulta_sql(pergunta: str, esquema: str, historico_txt: str) -> str | None:
    prompt_sistema = f"""
Você é um especialista em PostgreSQL para o sistema da Biblioteca Amana.
Seu trabalho é decidir se a pergunta do usuário precisa de uma consulta SQL no banco de dados PostgreSQL.

{CLASSIFICACOES_ESTANTE}

Esquema do banco de dados '{POSTGRESQL_DATABASE}':
{esquema}

Regras obrigatórias:
1. Retorne APENAS um JSON válido no formato: {{"precisa_sql": true, "sql": "SELECT ..."}} ou {{"precisa_sql": false, "sql": ""}}.
2. Gere SOMENTE consultas SELECT compatíveis com PostgreSQL (use ILIKE para buscas textuais sem diferenciar maiúsculas/minúsculas).
3. Quando o usuário citar um assunto por extenso (ex.: "Filosofia", "Budismo", "Poesia"), considere tanto o nome quanto a sigla correspondente da estante (ex.: 'FIL', 'BUD', 'POE').
4. Nunca use INSERT, UPDATE, DELETE, DROP ou ALTER.
""".strip()

    user_msg = f"Histórico recente:\n{historico_txt}\n\nPergunta atual: {pergunta}"

    resp = cliente_groq().chat.completions.create(
        model=MODEL_GROQ,
        temperature=0,
        messages=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": user_msg},
        ],
    )
    conteudo = resp.choices[0].message.content.strip()
    match = re.search(r"\{.*\}", conteudo, re.DOTALL)
    if not match:
        return None

    dados = json.loads(match.group(0))
    if dados.get("precisa_sql") and dados.get("sql"):
        return validar_sql_postgres(dados["sql"])
    return None


def gerar_resposta_final(
    pergunta: str,
    historico_txt: str,
    contexto_rag: str,
    df_sql: pd.DataFrame | None,
    sql_executado: str | None,
    erro_sql: str | None,
) -> str:
    dados_sql_txt = ""
    if df_sql is not None:
        if df_sql.empty:
            dados_sql_txt = "A consulta SQL no PostgreSQL foi executada, mas retornou 0 registros."
        else:
            dados_sql_txt = (
                f"SQL executado: {sql_executado}\n"
                f"Total de linhas retornadas: {len(df_sql)} (mostrando até {MAX_LINHAS_IA}):\n"
                f"{df_sql.head(MAX_LINHAS_IA).to_markdown(index=False)}"
            )
    elif erro_sql:
        dados_sql_txt = f"Aviso ao consultar o banco PostgreSQL: {erro_sql}"

    prompt_sistema = f"""
Você é o assistente virtual oficial da Biblioteca Amana.
Responda em português, de forma cordial, clara e objetiva.

{CLASSIFICACOES_ESTANTE}

Diretrizes:
- Utilize os resultados do banco de dados PostgreSQL e/ou os trechos dos documentos (RAG) quando disponíveis.
- Se não houver registros no banco nem nos documentos para o que foi pedido, informe claramente ao usuário e sugira verificar o título, autor ou sigla da estante.
- Nunca invente livros, autores ou códigos que não estejam nos dados fornecidos.
""".strip()

    contexto_usuario = f"""
Histórico recente:
{historico_txt or "Sem histórico anterior."}

Contexto de documentos indexados (RAG):
{contexto_rag or "Nenhum trecho relevante encontrado nos documentos."}

Resultado do Banco de Dados PostgreSQL (Biblioteca_Amana):
{dados_sql_txt or "Nenhuma consulta SQL foi necessária."}

Pergunta do usuário:
{pergunta}
""".strip()

    resp = cliente_groq().chat.completions.create(
        model=MODEL_GROQ,
        temperature=0.2,
        messages=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": contexto_usuario},
        ],
    )
    return resp.choices[0].message.content.strip()


# ============================================================
# 5. INTERFACE STREAMLIT
# ============================================================
st.title("📚 Biblioteca Amana — Assistente Inteligente")

with st.sidebar:
    st.header("Conversas")
    if st.button("➕ Nova conversa", use_container_width=True):
        st.session_state["conversa_id"] = nova_conversa()
        st.rerun()

    conversas = listar_conversas()
    if not conversas:
        st.session_state["conversa_id"] = nova_conversa()
        conversas = listar_conversas()

    if "conversa_id" not in st.session_state:
        st.session_state["conversa_id"] = conversas[0][0]

    opcoes = {cid: titulo for cid, titulo in conversas}
    cid_atual = st.selectbox(
        "Histórico",
        options=list(opcoes.keys()),
        format_func=lambda k: opcoes[k],
        index=list(opcoes.keys()).index(st.session_state["conversa_id"])
        if st.session_state["conversa_id"] in opcoes
        else 0,
    )
    st.session_state["conversa_id"] = cid_atual

    st.divider()
    st.header("Documentos (RAG)")
    arquivos = st.file_uploader(
        "Enviar PDF, TXT, CSV ou XLSX",
        type=["pdf", "txt", "csv", "xlsx"],
        accept_multiple_files=True,
    )
    if arquivos and st.button("Indexar arquivos", use_container_width=True):
        for arq in arquivos:
            try:
                status = indexar(arq)
                st.success(status)
            except Exception as e:
                st.error(f"Erro em {arq.name}: {e}")

    st.divider()
    st.caption(f"Banco: `{POSTGRESQL_DATABASE}` ({POSTGRESQL_HOST}:{POSTGRESQL_PORT})")
    st.caption(f"Modelo Groq: `{MODEL_GROQ}`")

# Exibe mensagem inicial da Biblioteca Amana e histórico da conversa
mensagens = mensagens_da_conversa(cid_atual)

with st.chat_message("assistant", avatar="📚"):
    st.markdown(MENSAGEM_BOAS_VINDAS)

for msg in mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Entrada do usuário
pergunta = st.chat_input("Digite sua pergunta sobre o acervo ou documentos da Biblioteca Amana...")

if pergunta:
    guardar_mensagem(cid_atual, "user", pergunta)
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant", avatar="📚"):
        with st.spinner("Consultando Biblioteca Amana..."):
            historico_txt = resumir_historico(mensagens)
            contexto_rag = buscar_rag(pergunta)

            df_resultado = None
            sql_gerado = None
            erro_sql = None

            try:
                esquema_pg = obter_esquema_postgres()
                sql_gerado = planejar_consulta_sql(pergunta, esquema_pg, historico_txt)
                if sql_gerado:
                    df_resultado = executar_select_postgres(sql_gerado)
            except Exception as e:
                erro_sql = str(e)

            try:
                resposta = gerar_resposta_final(
                    pergunta=pergunta,
                    historico_txt=historico_txt,
                    contexto_rag=contexto_rag,
                    df_sql=df_resultado,
                    sql_executado=sql_gerado,
                    erro_sql=erro_sql,
                )
            except RateLimitError:
                resposta = "Limite de requisições da API Groq atingido no momento. Aguarde alguns segundos e tente novamente."
            except Exception as e:
                resposta = f"Ocorreu um erro ao gerar a resposta: {e}"

            st.markdown(resposta)

            if df_resultado is not None and not df_resultado.empty:
                with st.expander(f"Ver dados retornados do PostgreSQL ({len(df_resultado)} linhas)"):
                    if sql_gerado:
                        st.code(sql_gerado, language="sql")
                    st.dataframe(df_resultado, use_container_width=True)

    guardar_mensagem(cid_atual, "assistant", resposta)      

    # PowerShell
    # cd C:\Users\oscar\Python\20261021_carga\BI\m.l.py\chatGroq
    # python -m streamlit run app.py --server.fileWatcherType none
   

