const installed = { client: null };

jest.mock(
  "@zilliz/milvus2-sdk-node",
  () => ({
    MilvusClient: jest.fn(() => installed.client),
    DataType: {},
    MetricType: {},
    IndexType: {},
  }),
  { virtual: true }
);

jest.mock("../../../../utils/TextSplitter", () => ({
  TextSplitter: class TextSplitter {},
}));

jest.mock("../../../../models/systemSettings", () => ({
  SystemSettings: {},
}));

jest.mock(
  "uuid",
  () => ({
    v4: () => "id",
  }),
  { virtual: true }
);

jest.mock("../../../../utils/files", () => ({
  storeVectorResult: jest.fn(),
  cachedVectorInformation: jest.fn(),
}));

jest.mock("../../../../utils/helpers", () => ({
  toChunks: jest.fn(),
  getEmbeddingEngineSelection: jest.fn(),
}));

jest.mock("../../../../utils/chats", () => ({
  sourceIdentifier: jest.fn(),
}));

const COUNT_FIELD = "count(*)";

function sdkCount(queryResult) {
  return {
    status: queryResult.status,
    data: Number(queryResult.data[0][COUNT_FIELD]),
  };
}

function queryReply(status, rows) {
  return { status, data: rows };
}

function installClient(replies, collectionNames = []) {
  const client = {
    checkHealth: jest.fn().mockResolvedValue({ isHealthy: true }),
    query: jest.fn(async ({ collection_name: name }) => {
      if (!Object.prototype.hasOwnProperty.call(replies, name)) {
        throw new Error(`unexpected query for ${name}`);
      }
      return replies[name];
    }),
    listCollections: jest.fn().mockResolvedValue({
      collection_names: collectionNames,
    }),
  };
  client.count = jest.fn(async ({ collection_name: name }) =>
    sdkCount(
      await client.query({
        collection_name: name,
        output_fields: [COUNT_FIELD],
      })
    )
  );
  installed.client = client;
  return client;
}

function loadProvider(vectorDb) {
  jest.resetModules();
  process.env.VECTOR_DB = vectorDb;
  process.env.MILVUS_ADDRESS = "localhost:19530";
  process.env.ZILLIZ_ENDPOINT = "https://example.zilliz.cloud";
  process.env.ZILLIZ_API_TOKEN = "token";
  if (vectorDb === "zilliz") {
    const { Zilliz } = require("../../../../utils/vectorDbProviders/zilliz");
    return new Zilliz();
  }
  const { Milvus } = require("../../../../utils/vectorDbProviders/milvus");
  return new Milvus();
}

const liteMissing = queryReply(
  { error_code: "Success", code: 100, reason: "collection not found" },
  []
);
const standaloneMissing = queryReply(
  {
    error_code: "CollectionNotExists",
    code: 100,
    reason: "can't find collection: anythingllm_notes",
  },
  []
);
const legacyMissing = queryReply(
  {
    error_code: "UnexpectedError",
    code: 0,
    reason: "can't find collection: anythingllm_notes",
  },
  []
);
const legacyDefaultDbMissing = queryReply(
  {
    error_code: "UnexpectedError",
    code: 0,
    reason: "can't find collection default:anythingllm_notes",
  },
  []
);
const legacyConstructorMissing = queryReply(
  {
    error_code: "CollectionNotExists",
    code: 0,
    reason: "can't find collection: anythingllm_notes",
  },
  []
);

describe("Milvus namespaceCount", () => {
  const missingShapes = [
    ["Milvus Lite code 100", liteMissing],
    ["CollectionNotExists and code 100", standaloneMissing],
    ["UnexpectedError code 0 ending in can't find collection", legacyMissing],
    [
      "UnexpectedError code 0 ending in can't find collection default:",
      legacyDefaultDbMissing,
    ],
    [
      "CollectionNotExists code 0 ending in can't find collection",
      legacyConstructorMissing,
    ],
  ];

  test.each(missingShapes)(
    "counts a missing collection as 0 (%s)",
    async (_label, reply) => {
      installClient({ anythingllm_notes: reply });
      const provider = loadProvider("milvus");

      await expect(provider.namespaceCount("notes")).resolves.toBe(0);
    }
  );

  test("returns the count for an existing collection", async () => {
    const client = installClient({
      anythingllm_notes: queryReply(
        { error_code: "Success", code: 0, reason: "" },
        [{ [COUNT_FIELD]: "12" }]
      ),
    });
    const provider = loadProvider("milvus");

    await expect(provider.namespaceCount("notes")).resolves.toBe(12);
    expect(client.query).toHaveBeenCalledWith(
      expect.objectContaining({
        collection_name: "anythingllm_notes",
        output_fields: [COUNT_FIELD],
      })
    );
  });

  test("returns 0 when an existing collection has no vectors", async () => {
    installClient({
      anythingllm_notes: queryReply(
        { error_code: "Success", code: 0, reason: "" },
        [{ [COUNT_FIELD]: 0 }]
      ),
    });
    const provider = loadProvider("milvus");

    await expect(provider.namespaceCount("notes")).resolves.toBe(0);
  });

  test("throws when code 100 is not a missing-collection reply", async () => {
    installClient({
      anythingllm_notes: queryReply(
        {
          error_code: "Success",
          code: 100,
          reason: "collection not loaded",
        },
        []
      ),
    });
    const provider = loadProvider("milvus");

    await expect(provider.namespaceCount("notes")).rejects.toThrow(
      /collection not loaded/
    );
  });

  test("throws when the count status is some other error", async () => {
    installClient({
      anythingllm_notes: queryReply(
        {
          error_code: "UnexpectedError",
          code: 101,
          reason: "collection not loaded",
        },
        []
      ),
    });
    const provider = loadProvider("milvus");

    await expect(provider.namespaceCount("notes")).rejects.toThrow(
      /collection not loaded/
    );
  });

  test("throws when UnexpectedError names a missing collection but also sets another code", async () => {
    installClient({
      anythingllm_notes: queryReply(
        {
          error_code: "UnexpectedError",
          code: 7,
          reason: "can't find collection: anythingllm_notes",
        },
        []
      ),
    });
    const provider = loadProvider("milvus");

    await expect(provider.namespaceCount("notes")).rejects.toThrow(
      /can't find collection: anythingllm_notes/
    );
  });

  test("throws when a success reply has no count row", async () => {
    installClient({
      anythingllm_notes: queryReply(
        { error_code: "Success", code: 0, reason: "" },
        []
      ),
    });
    const provider = loadProvider("milvus");

    await expect(provider.namespaceCount("notes")).rejects.toThrow(
      /no count\(\*\) row/
    );
  });

  test("throws when a success reply's row has no count field", async () => {
    installClient({
      anythingllm_notes: queryReply(
        { error_code: "Success", code: 0, reason: "" },
        [{ id: "row" }]
      ),
    });
    const provider = loadProvider("milvus");

    await expect(provider.namespaceCount("notes")).rejects.toThrow(
      /no count\(\*\) row/
    );
  });

  test("Zilliz counts a missing collection as 0", async () => {
    installClient({ anythingllm_notes: liteMissing });
    const provider = loadProvider("zilliz");

    await expect(provider.namespaceCount("notes")).resolves.toBe(0);
  });
});

describe("Milvus totalVectors", () => {
  test("sums existing collections and counts one that disappeared as 0", async () => {
    installClient(
      {
        anythingllm_alpha: queryReply(
          { error_code: "Success", code: 0, reason: "" },
          [{ [COUNT_FIELD]: "4" }]
        ),
        anythingllm_beta: liteMissing,
        anythingllm_gamma: queryReply(
          { error_code: "Success", code: 0, reason: "" },
          [{ [COUNT_FIELD]: 5 }]
        ),
      },
      ["anythingllm_alpha", "foreign_collection", "anythingllm_beta", "anythingllm_gamma"]
    );
    const provider = loadProvider("milvus");

    await expect(provider.totalVectors()).resolves.toBe(9);
  });

  test("throws when a listed collection fails for some other reason", async () => {
    installClient(
      {
        anythingllm_alpha: queryReply(
          { error_code: "Success", code: 0, reason: "" },
          [{ [COUNT_FIELD]: "4" }]
        ),
        anythingllm_beta: queryReply(
          {
            error_code: "IllegalArgument",
            code: 5,
            reason: "bad expr",
          },
          []
        ),
      },
      ["anythingllm_alpha", "anythingllm_beta"]
    );
    const provider = loadProvider("milvus");

    await expect(provider.totalVectors()).rejects.toThrow(/bad expr/);
  });
});
