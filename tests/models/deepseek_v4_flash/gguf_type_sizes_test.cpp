// GGML block-geometry contract for the ds4 GGUF loader (candidate GF0003).
//
// The production loader in src/models/deepseek_v4_flash/runtime/model_data.cpp
// sizes every tensor table entry from its own `gguf_types` table via
// tensor_nbytes(), stores the result in ds4_tensor::bytes during parse_tensors
// and rejects files whose tensors do not fit the mapped extent there.  The
// GGML/GGUF format fixes the per-block byte geometry per storage type
// (corroborated by src/formats/gguf/cpp/gguf_reader.cpp QuantizedRowBytes,
// the vendored ggml-common.h static asserts and the model's own
// kernels/rocm/mmq/ds4_ggml_stubs.h):
//   Q8_1   = 36 bytes per 32 elements
//   IQ1_S  = 50 bytes per 256 elements
//   IQ4_NL = 18 bytes per 32 elements
// A compliant loader must (a) report exactly these t->bytes values and
// (b) accept a file whose data section reserves exactly the canonical extent
// while rejecting a file whose canonical extent exceeds the data section.
//
// The production .cpp is compiled into this test translation unit (same
// pattern as continuation_identity_test.cpp compiling its production source)
// so the file-local model_open()/parse_tensors()/tensor_nbytes()/gguf_types
// chain runs unmodified.  The expected values below are hand-calculated from
// the format specification and are independent of the table under test.
// Stub definitions stand in for the ROCm-only entry points of other model
// translation units; the GGUF parse path exercised here never calls them.

#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include GUFO_DS4_MODEL_DATA_CPP

// ---------------------------------------------------------------------------
// Link stubs for symbols the production translation unit references from the
// ROCm backend (resident_api.h) and from other model translation units.  The
// CPU GGUF header parse path never executes them.
// ---------------------------------------------------------------------------
extern "C" {
int ds4_gpu_init(void) {
  return 1;
}
void ds4_gpu_cleanup(void) {}
int ds4_gpu_set_model_fd(gufo::platform::PlatformFile fd) {
  (void)fd;
  return 1;
}
int ds4_gpu_set_model_map_range(const void* model_map, uint64_t model_size,
                                uint64_t map_offset, uint64_t map_size,
                                uint64_t max_tensor_bytes) {
  (void)model_map;
  (void)model_size;
  (void)map_offset;
  (void)map_size;
  (void)max_tensor_bytes;
  return 1;
}
int ds4_gpu_register_q8_f16_weights(const void* model_map, uint64_t model_size,
                                    const struct ds4_gpu_q8_f16_weight* weights,
                                    uint32_t count) {
  (void)model_map;
  (void)model_size;
  (void)weights;
  (void)count;
  return 1;
}
int ds4_gpu_reserve_support_map(const void* support_map, uint64_t support_size,
                                uint64_t arena_bytes) {
  (void)support_map;
  (void)support_size;
  (void)arena_bytes;
  return 1;
}
int ds4_gpu_cache_support_range(const void* support_map, uint64_t support_size,
                                uint64_t offset, uint64_t bytes,
                                const char* label) {
  (void)support_map;
  (void)support_size;
  (void)offset;
  (void)bytes;
  (void)label;
  return 1;
}
void ds4_gpu_release_support_map(void) {}
int ds4_gpu_cache_model_range(const void* model_map, uint64_t model_size,
                              uint64_t offset, uint64_t bytes,
                              const char* label) {
  (void)model_map;
  (void)model_size;
  (void)offset;
  (void)bytes;
  (void)label;
  return 1;
}
int ds4_gpu_cache_model_f16_rows(const void* model_map, uint64_t model_size,
                                 uint64_t offset, uint64_t in_dim,
                                 uint64_t out_dim, const char* label) {
  (void)model_map;
  (void)model_size;
  (void)offset;
  (void)in_dim;
  (void)out_dim;
  (void)label;
  return 1;
}
int ds4_gpu_release_model_staging(void) {
  return 1;
}
}  // extern "C"

void ds4_rocm_graph_destroy(ds4_rocm_graph* graph) {
  (void)graph;
}
ds4_vocab* ds4_vocab_create(const ds4_model* model) {
  (void)model;
  return nullptr;
}
void ds4_vocab_destroy(ds4_vocab* vocab) {
  (void)vocab;
}
int ds4_vocab_size(const ds4_vocab* vocab) {
  (void)vocab;
  return 0;
}

namespace gguf_sizes {

// Fixed oracle contract.  The emitted contract_sha256 is the SHA-256 of the
// exact text below; it never changes between runs.  Canonical block geometry
// per the GGML specification (block_q8_1 = 32 int8 + 2 fp16 d + 2 fp16 m = 36;
// block_iq1_s = 2 fp16 d + 32 qs + 16 qh = 50; block_iq4_nl = 2 fp16 d + 16 qs
// = 18), plus the acceptance outcomes this test checks on the ds4 loader.
constexpr char kContractText[] =
    "GF0003 ds4 GGML block geometry contract: Q8_1=36/32, IQ1_S=50/256, "
    "IQ4_NL=18/32 bytes-per-block. Loader cases: f32[256] reserved 1024 "
    "accept t.bytes==1024; q8_0[32] reserved 34 accept t.bytes==34; missing "
    "second tensor record reject truncated; iq4_nl[256] reserved 144 accept "
    "t.bytes==144; iq4_nl[256] reserved 64 reject extent; q8_1[32] reserved "
    "36 accept t.bytes==36; iq1_s[256] reserved 50 accept t.bytes==50; "
    "table sweep ids 9/19/20 vs 32x36,256x50,32x18; "
    "tensor_nbytes(9,32)==36, tensor_nbytes(19,256)==50, "
    "tensor_nbytes(20,256)==144.";
constexpr char kContractSha256[] =
    "121ff6da2f995b479dffbc88b81148681ddfcad914272915f51bdf15c3856281";

// Drift guard for the literal above: SHA-256 over the contract is computed
// once offline and pinned; this cheap FNV-1a (same hash family the loader
// uses internally) plus the exact length catches accidental edits of the
// contract text in either mode before any case runs.
constexpr uint64_t kContractFnv1a = 0x718efda2baa26c7dull;
constexpr size_t kContractLength = 539;

// GGML storage type ids from the GGUF specification.
constexpr uint32_t kTypeF32 = 0;
constexpr uint32_t kTypeQ8_0 = 8;
constexpr uint32_t kTypeQ8_1 = 9;
constexpr uint32_t kTypeIQ1_S = 19;
constexpr uint32_t kTypeIQ4_NL = 20;

int g_failures = 0;
unsigned g_case_counter = 0;

void append_u32(std::vector<uint8_t>* out, uint32_t v) {
  out->insert(out->end(), reinterpret_cast<const uint8_t*>(&v),
              reinterpret_cast<const uint8_t*>(&v) + sizeof(v));
}

void append_u64(std::vector<uint8_t>* out, uint64_t v) {
  out->insert(out->end(), reinterpret_cast<const uint8_t*>(&v),
              reinterpret_cast<const uint8_t*>(&v) + sizeof(v));
}

void append_string(std::vector<uint8_t>* out, const char* s) {
  append_u64(out, strlen(s));
  out->insert(out->end(), s, s + strlen(s));
}

// Writes one GGUF v3 file: header, `records` tensor records while the header
// claims `n_tensors`, 32-byte alignment padding and a data section of exactly
// `reserved_bytes` filler.  The data section length is the only thing derived
// from the caller; nothing here consults the loader table.
std::vector<uint8_t> BuildGguf(uint32_t type, uint64_t elements,
                               uint64_t reserved_bytes, uint64_t n_tensors,
                               uint64_t records = 1) {
  std::vector<uint8_t> out;
  append_u32(&out, 0x46554747u);  // "GGUF"
  append_u32(&out, 3);            // version 3
  append_u64(&out, n_tensors);
  append_u64(&out, 0);  // n_kv
  for (uint64_t i = 0; i < records; i++) {
    append_string(&out, "blk.0.w.weight");
    append_u32(&out, 1);  // n_dims
    append_u64(&out, elements);
    append_u32(&out, type);
    append_u64(&out, 0);  // rel offset
  }
  while (out.size() % 32 != 0)
    out.push_back(0);
  out.insert(out.end(), static_cast<size_t>(reserved_bytes), 0xAB);
  return out;
}

// The same file with the byte stream cut at exactly `length`, e.g. in the
// middle of a promised second tensor record so the cursor hits the real EOF.
std::vector<uint8_t> CutTo(std::vector<uint8_t> bytes, size_t length) {
  bytes.resize(length);
  return bytes;
}

// Byte offset just past the single tensor record that BuildGguf(...,1) writes:
// 24-byte header plus name(8+14) ndim(4) one dim(8) type(4) rel offset(8).
constexpr size_t kRecordEndOffset = 24 + (8 + 14) + 4 + 8 + 4 + 8;

class TempGguf {
public:
  explicit TempGguf(const char* tag, std::vector<uint8_t> bytes) {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("gufo_gf0003_" + std::to_string(g_case_counter++) + "_" + tag +
             "_" + std::to_string(stamp) + ".gguf");
    std::ofstream file(path_, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    file.close();
  }
  ~TempGguf() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
  const std::filesystem::path& path() const { return path_; }

private:
  std::filesystem::path path_;
};

struct OpenOutcome {
  bool opened = false;
  uint64_t bytes = 0;
  std::string error;
};

// Runs the production parse entry (model_open -> parse_metadata ->
// parse_tensors -> tensor_nbytes + extent validation) on the file.
OpenOutcome RunModelOpen(const std::filesystem::path& path) {
  OpenOutcome outcome;
  // Same raw allocation pattern as ds4_engine_open()/ds4_dspark_open().
  ds4_model* m = static_cast<ds4_model*>(calloc(1, sizeof(ds4_model)));
  if (!m) {
    outcome.error = "test allocation failed";
    return outcome;
  }
  try {
    model_open(m, path.c_str());
    outcome.opened = true;
    outcome.bytes = m->n_tensors > 0 ? m->tensors[0].bytes : 0;
    model_close(m);
  } catch (const std::exception& error) {
    outcome.error = error.what();
    // The partially opened mapping is reclaimed at process exit; the
    // production error path (ds4_engine_open) likewise abandons it.
  }
  free(m);
  return outcome;
}

void CheckContractIntact() {
  uint64_t hash = 14695981039346656037ull;
  const size_t length = sizeof(kContractText) - 1;
  for (size_t i = 0; i < length; i++) {
    hash ^= static_cast<uint8_t>(kContractText[i]);
    hash *= 1099511628211ull;
  }
  if (length != kContractLength || hash != kContractFnv1a) {
    ++g_failures;
    printf(
        "[FAIL] contract_guard: contract text drifted (length %zu, "
        "fnv %016llx)\n",
        length, (unsigned long long)hash);
    return;
  }
  printf("[PASS] contract_guard: pinned contract text intact\n");
}

void ExpectAccept(const char* case_name, uint32_t type, uint64_t elements,
                  uint64_t canonical_bytes) {
  // File reserves exactly the canonical encoded extent; the tensor tail is
  // the end of the data section, so a wrong (too large) block size makes
  // the loader reject a well-formed file and a wrong (too small) block
  // size mislabels t->bytes.
  TempGguf file(case_name, BuildGguf(type, elements, canonical_bytes, 1));
  OpenOutcome outcome = RunModelOpen(file.path());
  if (!outcome.opened) {
    ++g_failures;
    printf(
        "[FAIL] %s: expected accept of a file reserving %llu canonical "
        "bytes, loader threw: %s\n",
        case_name, (unsigned long long)canonical_bytes, outcome.error.c_str());
    return;
  }
  if (outcome.bytes != canonical_bytes) {
    ++g_failures;
    printf(
        "[FAIL] %s: t->bytes=%llu expected %llu (canonical GGML "
        "extent)\n",
        case_name, (unsigned long long)outcome.bytes,
        (unsigned long long)canonical_bytes);
    return;
  }
  printf("[PASS] %s: accepted, t->bytes=%llu matches canonical extent\n",
         case_name, (unsigned long long)outcome.bytes);
}

void ExpectReject(const char* case_name, const std::filesystem::path& path,
                  const char* expected_fragment) {
  OpenOutcome outcome = RunModelOpen(path);
  if (outcome.opened) {
    ++g_failures;
    printf(
        "[FAIL] %s: expected rejection (%s), loader accepted the file "
        "with t->bytes=%llu\n",
        case_name, expected_fragment, (unsigned long long)outcome.bytes);
    return;
  }
  if (outcome.error.find(expected_fragment) == std::string::npos) {
    ++g_failures;
    printf("[FAIL] %s: threw but message \"%s\" lacks \"%s\"\n", case_name,
           outcome.error.c_str(), expected_fragment);
    return;
  }
  printf("[PASS] %s: rejected (%s)\n", case_name, outcome.error.c_str());
}

void ExpectNbytes(const char* case_name, uint32_t type, uint64_t elements,
                  uint64_t expected) {
  uint64_t bytes = 0;
  const bool ok = tensor_nbytes(type, elements, &bytes);
  if (!ok || bytes != expected) {
    ++g_failures;
    printf(
        "[FAIL] nbytes_%s: tensor_nbytes(%u,%llu)=%llu (ok=%d) "
        "expected %llu\n",
        case_name, type, (unsigned long long)elements,
        (unsigned long long)bytes, ok ? 1 : 0, (unsigned long long)expected);
    return;
  }
  printf("[PASS] nbytes_%s: tensor_nbytes(%u,%llu)=%llu\n", case_name, type,
         (unsigned long long)elements, (unsigned long long)bytes);
}

// Hand-written canonical GGML geometry for every row the loader table
// populates (ids follow the GGML/GGUF type enum; ids 4 and 5 are the retired
// Q4_2/Q4_3 and must stay unpopulated).
struct CanonicalRow {
  uint32_t id;
  const char* name;
  uint32_t block_elems;
  uint32_t block_bytes;
};
constexpr CanonicalRow kCanonical[] = {
    {0, "f32", 1, 4},         {1, "f16", 1, 2},
    {2, "q4_0", 32, 18},      {3, "q4_1", 32, 20},
    {6, "q5_0", 32, 22},      {7, "q5_1", 32, 24},
    {8, "q8_0", 32, 34},      {9, "q8_1", 32, 36},
    {10, "q2_k", 256, 84},    {11, "q3_k", 256, 110},
    {12, "q4_k", 256, 144},   {13, "q5_k", 256, 176},
    {14, "q6_k", 256, 210},   {15, "q8_k", 256, 292},
    {16, "iq2_xxs", 256, 66}, {17, "iq2_xs", 256, 74},
    {18, "iq3_xxs", 256, 98}, {19, "iq1_s", 256, 50},
    {20, "iq4_nl", 32, 18},   {21, "iq3_s", 256, 110},
    {22, "iq2_s", 256, 82},   {23, "iq4_xs", 256, 136},
    {24, "i8", 1, 1},         {25, "i16", 1, 2},
    {26, "i32", 1, 4},        {27, "i64", 1, 8},
    {28, "f64", 1, 8},        {29, "iq1_m", 256, 56},
    {30, "bf16", 1, 2},
};

void CheckTableSweep() {
  std::string mismatches;
  for (const CanonicalRow& row : kCanonical) {
    const gguf_type_info* info = tensor_type(row.id);
    if (!info) {
      mismatches += "; id " + std::to_string(row.id) + " unpopulated";
      continue;
    }
    if (strcmp(info->name, row.name) != 0 ||
        info->block_elems != row.block_elems ||
        info->block_bytes != row.block_bytes) {
      mismatches += "; id " + std::to_string(row.id) + " " + info->name +
                    " table " + std::to_string(info->block_elems) + "x" +
                    std::to_string(info->block_bytes) + " != canonical " +
                    std::to_string(row.block_elems) + "x" +
                    std::to_string(row.block_bytes);
    }
  }
  for (uint32_t id : {4u, 5u}) {
    if (tensor_type(id) != nullptr) {
      mismatches +=
          "; retired id " + std::to_string(id) + " must stay unpopulated";
    }
  }
  if (!mismatches.empty()) {
    ++g_failures;
    printf(
        "[FAIL] table_sweep: gguf_types deviates from canonical GGML "
        "geometry:%s\n",
        mismatches.c_str());
    return;
  }
  printf(
      "[PASS] table_sweep: all populated rows match canonical GGML "
      "geometry\n");
}

}  // namespace gguf_sizes

int main(int argc, char** argv) {
  const bool control_only = argc > 1 && strcmp(argv[1], "--control-only") == 0;

  using namespace gguf_sizes;

  CheckContractIntact();

  // Nearby controls: correct table rows and the independent truncation
  // rejection must keep working; they pass on the unfixed baseline.
  ExpectAccept("ctrl_f32_exact", kTypeF32, 256, 256 * 4);
  ExpectAccept("ctrl_q8_0_tail", kTypeQ8_0, 32, 34);
  {
    // n_tensors claims a second record and the byte stream ends exactly
    // where that record would start: the parse cursor hits the real EOF.
    TempGguf truncated(
        "ctrl_trunc_table",
        CutTo(BuildGguf(kTypeQ8_0, 32, 34, 2), kRecordEndOffset));
    ExpectReject("ctrl_truncated_table", truncated.path(),
                 "truncated GGUF file");
  }
  ExpectNbytes("ctrl_q8_0", kTypeQ8_0, 32, 34);

  if (!control_only) {
    // Contract rows under investigation (GGML block size, bytes/elements).
    ExpectNbytes("iq4_nl_256", kTypeIQ4_NL, 256, 144);
    ExpectNbytes("q8_1_32", kTypeQ8_1, 32, 36);
    ExpectNbytes("iq1_s_256", kTypeIQ1_S, 256, 50);
    CheckTableSweep();

    // IQ4_NL tensor whose true encoded size (8 x 18 = 144) exactly fills
    // the aligned data section.
    ExpectAccept("iq4_nl_exact", kTypeIQ4_NL, 256, 144);
    // IQ4_NL file truncated below its canonical extent: the loader must
    // reject it like every other GGUF reader instead of sizing the tensor
    // to a smaller byte count that happens to fit.
    {
      TempGguf truncated("iq4_nl_short", BuildGguf(kTypeIQ4_NL, 256, 64, 1));
      ExpectReject("iq4_nl_truncated", truncated.path(),
                   "tensor points outside GGUF file");
    }
    // Q8_1 / IQ1_S tensors sized exactly at the data-section end: the
    // file reserves the canonical bytes, so a correct loader accepts them.
    ExpectAccept("q8_1_tail", kTypeQ8_1, 32, 36);
    ExpectAccept("iq1_s_tail", kTypeIQ1_S, 256, 50);
  }

  printf("ds4 gguf type sizes: %d case(s) failed%s; contract %zu bytes\n",
         g_failures, control_only ? " (control-only mode)" : "",
         sizeof(kContractText) - 1);
  printf(
      "GUFO_CHECK {\"case_id\":\"GF0003\",\"status\":\"%s\","
      "\"contract_sha256\":\"%s\",\"executed\":true}\n",
      g_failures == 0 ? "pass" : "fail", kContractSha256);
  fflush(stdout);
  return g_failures == 0 ? 0 : 1;
}
