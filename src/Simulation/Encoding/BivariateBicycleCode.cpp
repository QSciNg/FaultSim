////////////////////////////////////////////////////////////
/// @file BivariateBicycleCode.cpp
/// @brief Construction of bivariate bicycle codes, their logical operators and their encoding.
///
/// Implements the presets, the text form of the parameters, the check matrices, the search, pairing and validation
/// of logical operators, and the encoding class that prepares logical states.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "BivariateBicycleCode.hpp"

#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Pauli.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <algorithm>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>

////////////////////////////////////////////////////////////
/// @brief Preset codes of Bravyi et al. 2024; the term order matches the order as given in Table 3.
////////////////////////////////////////////////////////////
static const std::array<BivariateBicycleParameters, 5> BIVARIATE_BICYCLE_PRESETS = {{
    {6, 6, {{{3, 0}, {0, 1}, {0, 2}}}, {{{0, 3}, {1, 0}, {2, 0}}}, 6},  // [[72, 12, 6]]
    {15, 3, {{{9, 0}, {0, 1}, {0, 2}}}, {{{0, 0}, {2, 0}, {7, 0}}}, 10},  // [[90, 8, 10]]
    {9, 6, {{{3, 0}, {0, 1}, {0, 2}}}, {{{0, 3}, {1, 0}, {2, 0}}}, 10},  // [[108, 8, 10]]
    {12, 6, {{{3, 0}, {0, 1}, {0, 2}}}, {{{0, 3}, {1, 0}, {2, 0}}}, 12},  // [[144, 12, 12]]
    {12, 12, {{{3, 0}, {0, 2}, {0, 7}}}, {{{0, 3}, {1, 0}, {2, 0}}}, 18},  // [[288, 12, 18]]
}};

////////////////////////////////////////////////////////////
/// @brief Converts a size to an Eigen index.
///
/// @param value Matrix dimension or index.
/// @return The same value as Eigen::Index.
////////////////////////////////////////////////////////////
static Eigen::Index ToIndex(const std::size_t value) {
  return static_cast<Eigen::Index>(value);
}

////////////////////////////////////////////////////////////
/// @brief Reads one term of a polynomial.
///
/// @param text Term without whitespace.
/// @param l Order of x.
/// @param m Order of y.
/// @return Term with reduced exponents.
/// @throws std::invalid_argument If the text is not `1`, `x<i>`, `y<j>` or `x<i>y<j>`.
////////////////////////////////////////////////////////////
static BivariateBicycleTerm ParseTerm(const std::string& text, const std::size_t l, const std::size_t m) {
  if (text == "1") {
    return {};
  }
  BivariateBicycleTerm term;
  std::size_t position = 0;
  const auto ReadPower = [&](const char variable, const std::size_t order) -> std::size_t {
    if ((position >= text.size()) || (text[position] != variable)) {
      return 0;
    }
    const std::size_t begin = ++position;
    while ((position < text.size()) && (text[position] >= '0') && (text[position] <= '9')) {
      ++position;
    }
    const std::size_t exponent =
        ((position == begin) ? 1 : ParseSize(text.substr(begin, position - begin), "ParseTerm exponent"));
    return exponent % order;
  };
  term.xExponent = ReadPower('x', l);
  term.yExponent = ReadPower('y', m);
  if (text.empty() || (position != text.size())) {
    throw std::invalid_argument("ParseTerm: expected a term 1, x<i>, y<j> or x<i>y<j>, got '" + text + "'.");
  }
  return term;
}

////////////////////////////////////////////////////////////
/// @brief Reads a polynomial with three terms.
///
/// @param text Terms joined by '+', without whitespace.
/// @param l Order of x.
/// @param m Order of y.
/// @return Terms in the order of the text.
/// @throws std::invalid_argument If the text does not hold three valid terms.
////////////////////////////////////////////////////////////
static std::array<BivariateBicycleTerm, 3> ParsePolynomial(
    const std::string& text,
    const std::size_t l,
    const std::size_t m) {
  const std::vector<std::string> terms = SplitStringEveryDelimiter(text, '+');
  if (terms.size() != 3) {
    throw std::invalid_argument("ParsePolynomial: a polynomial needs three terms, got '" + text + "'.");
  }
  return {ParseTerm(terms[0], l, m), ParseTerm(terms[1], l, m), ParseTerm(terms[2], l, m)};
}

////////////////////////////////////////////////////////////
/// @brief Writes a polynomial with explicit exponents.
///
/// @param terms Terms of the polynomial.
/// @return Terms joined by '+', in their order.
////////////////////////////////////////////////////////////
static std::string FormatPolynomial(const std::array<BivariateBicycleTerm, 3>& terms) {
  std::string text;
  for (const BivariateBicycleTerm& term : terms) {
    if (!text.empty()) {
      text += '+';
    }
    if (term == BivariateBicycleTerm{}) {
      text += '1';
      continue;
    }
    if (term.xExponent > 0) {
      text += "x" + std::to_string(term.xExponent);
    }
    if (term.yExponent > 0) {
      text += "y" + std::to_string(term.yExponent);
    }
  }
  return text;
}

////////////////////////////////////////////////////////////
/// @brief Returns the row indices of a matrix in order of increasing weight of the row; rows of equal weight keep their order.
///
/// @param matrix Binary matrix.
/// @return Sorted row indices.
////////////////////////////////////////////////////////////
static std::vector<std::size_t> RowsByWeight(const Mod2Matrix& matrix) {
  const Eigen::VectorXi weights = matrix.cast<int>().rowwise().sum();
  std::vector<std::size_t> rows(static_cast<std::size_t>(matrix.rows()));
  std::iota(rows.begin(), rows.end(), std::size_t{0});
  std::stable_sort(rows.begin(), rows.end(), [&weights](const std::size_t left, const std::size_t right) {
    return weights(ToIndex(left)) < weights(ToIndex(right));
  });
  return rows;
}

////////////////////////////////////////////////////////////
/// @brief Copies chosen rows of a matrix.
///
/// @param matrix Matrix to copy from.
/// @param rows Row indices.
/// @return Matrix holding the chosen rows in the given order.
////////////////////////////////////////////////////////////
static Mod2Matrix SelectRows(const Mod2Matrix& matrix, const std::vector<std::size_t>& rows) {
  Mod2Matrix selected(ToIndex(rows.size()), matrix.cols());
  for (std::size_t index = 0; index < rows.size(); ++index) {
    selected.row(ToIndex(index)) = matrix.row(ToIndex(rows[index]));
  }
  return selected;
}

////////////////////////////////////////////////////////////
/// @brief Splits encoding arguments into code parameters and round count.
///
/// @param encodingArgs Preset name or `l|m|A|B|d`, optionally followed by `|r`.
/// @return Code parameters and round count, which is the distance when omitted.
/// @throws std::invalid_argument If the parameters or the round count are malformed.
/// @throws std::overflow_error If l m exceeds BIVARIATE_BICYCLE_MAX_BLOCK_SIZE.
////////////////////////////////////////////////////////////
static std::pair<BivariateBicycleParameters, std::size_t> ParseEncodingArguments(const std::string& encodingArgs) {
  const std::size_t fieldCount = SplitStringEveryDelimiter(encodingArgs, '|').size();
  if ((fieldCount != 1) && (fieldCount != 2) && (fieldCount != 5) && (fieldCount != 6)) {
    throw std::invalid_argument(
        "BivariateBicycleCode: expected a preset or l|m|A|B|d, optionally followed by |r, got '" + encodingArgs + "'");
  }
  if ((fieldCount == 1) || (fieldCount == 5)) {
    const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(encodingArgs);
    return {parameters, parameters.distance};
  }
  const std::size_t delimiter = encodingArgs.rfind('|');
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(encodingArgs.substr(0, delimiter));
  const std::size_t rounds =
      ParsePositiveSize(RemoveWhitespace(encodingArgs.substr(delimiter + 1)), "BivariateBicycleCode rounds");
  return {parameters, rounds};
}

////////////////////////////////////////////////////////////
/// @brief Lists the data qubits on which a physical operator acts.
///
/// @param operators Matrix with one operator per row and one column per data qubit.
/// @param row Row of the operator.
/// @param blockSize Number l m of X check qubits, whose indices come before those of the data qubits.
/// @return Physical coordinates in increasing order.
////////////////////////////////////////////////////////////
static std::vector<QubitCoordinates> GetOperatorSupport(
    const Mod2Matrix& operators,
    const std::size_t row,
    const std::size_t blockSize) {
  std::vector<QubitCoordinates> support;
  for (Eigen::Index column = 0; column < operators.cols(); ++column) {
    if (operators(ToIndex(row), column) != 0) {
      support.push_back(
          {CheckedIntegerCast<std::uint16_t>(
               blockSize + static_cast<std::size_t>(column), "BivariateBicycleCode data qubit index"),
           0});
    }
  }
  return support;
}

////////////////////////////////////////////////////////////
/// @brief Places gates in the earliest layers that keep the order of gates on every qubit.
///
/// @param gates Gate labels and targets in execution order.
/// @return Circuit in which no qubit is used twice in a layer.
////////////////////////////////////////////////////////////
static CircuitLayout ScheduleGates(const std::vector<std::pair<std::string, std::vector<QubitCoordinates>>>& gates) {
  CircuitLayout circuit;
  std::map<QubitCoordinates, std::size_t> nextFreeLayer;
  for (const auto& [label, qubits] : gates) {
    std::size_t layer = 0;
    for (const QubitCoordinates& qubit : qubits) {
      layer = std::max(layer, nextFreeLayer[qubit]);
    }
    if (layer >= circuit.size()) {
      circuit.resize(layer + 1);
    }
    for (const QubitCoordinates& qubit : qubits) {
      circuit[layer][label].push_back(qubit);
      nextFreeLayer[qubit] = layer + 1;
    }
  }
  return circuit;
}

BivariateBicycleParameters ParseBivariateBicycleParameters(const std::string& text) {
  const std::vector<std::string> fields = SplitStringEveryDelimiter(RemoveWhitespace(text), '|');
  if (fields.size() == 1) {
    const std::size_t dataQubitCount = ParsePositiveSize(fields[0], "ParseBivariateBicycleParameters preset");
    for (const BivariateBicycleParameters& preset : BIVARIATE_BICYCLE_PRESETS) {
      if (2 * preset.l * preset.m == dataQubitCount) {
        return preset;
      }
    }
    throw std::invalid_argument("ParseBivariateBicycleParameters: no preset has " + fields[0] + " data qubits.");
  }
  if (fields.size() != 5) {
    throw std::invalid_argument("ParseBivariateBicycleParameters: expected a preset or l|m|A|B|d, got '" + text + "'.");
  }
  BivariateBicycleParameters parameters;
  parameters.l = ParsePositiveSize(fields[0], "ParseBivariateBicycleParameters l");
  parameters.m = ParsePositiveSize(fields[1], "ParseBivariateBicycleParameters m");
  parameters.aTerms = ParsePolynomial(fields[2], parameters.l, parameters.m);
  parameters.bTerms = ParsePolynomial(fields[3], parameters.l, parameters.m);
  parameters.distance = ParsePositiveSize(fields[4], "ParseBivariateBicycleParameters distance");
  ValidateBivariateBicycleParameters(parameters);
  return parameters;
}

std::string FormatBivariateBicycleParameters(const BivariateBicycleParameters& parameters) {
  for (const BivariateBicycleParameters& preset : BIVARIATE_BICYCLE_PRESETS) {
    if (parameters == preset) {
      return std::to_string(2 * preset.l * preset.m);
    }
  }
  return std::to_string(parameters.l) + "|" + std::to_string(parameters.m) + "|" + FormatPolynomial(parameters.aTerms) +
      "|" + FormatPolynomial(parameters.bTerms) + "|" + std::to_string(parameters.distance);
}

void ValidateBivariateBicycleParameters(const BivariateBicycleParameters& parameters) {
  if ((parameters.l == 0) || (parameters.m == 0) || (parameters.distance == 0)) {
    throw std::invalid_argument("ValidateBivariateBicycleParameters: l, m and the distance must be positive");
  }
  // The division avoids overflow of l * m.
  if (parameters.l > BIVARIATE_BICYCLE_MAX_BLOCK_SIZE / parameters.m) {
    throw std::overflow_error(
        "ValidateBivariateBicycleParameters: l * m exceeds " + std::to_string(BIVARIATE_BICYCLE_MAX_BLOCK_SIZE));
  }
  for (const std::array<BivariateBicycleTerm, 3>& terms : {parameters.aTerms, parameters.bTerms}) {
    for (const BivariateBicycleTerm& term : terms) {
      if ((term.xExponent >= parameters.l) || (term.yExponent >= parameters.m)) {
        throw std::invalid_argument("ValidateBivariateBicycleParameters: an exponent is not reduced modulo l or m");
      }
    }
    if ((terms[0] == terms[1]) || (terms[0] == terms[2]) || (terms[1] == terms[2])) {
      throw std::invalid_argument(
          "ValidateBivariateBicycleParameters: the terms of " + FormatPolynomial(terms) + " are not distinct");
    }
  }
}

Mod2Matrix BuildBivariateBicyclePolynomialMatrix(
    const Mod2Vector& polynomial,
    const std::size_t l,
    const std::size_t m) {
  if (polynomial.size() != ToIndex(l * m)) {
    throw std::invalid_argument("BuildBivariateBicyclePolynomialMatrix: the polynomial does not have length l * m");
  }
  Mod2Matrix matrix = Mod2Matrix::Zero(ToIndex(l * m), ToIndex(l * m));
  for (std::size_t index = 0; index < l * m; ++index) {
    if (polynomial(ToIndex(index)) == 0) {
      continue;
    }
    for (std::size_t row = 0; row < l * m; ++row) {
      const std::size_t xExponent = (row / m + index / m) % l;
      const std::size_t yExponent = (row % m + index % m) % m;
      matrix(ToIndex(row), ToIndex(xExponent * m + yExponent)) = 1;
    }
  }
  return matrix;
}

BivariateBicycleCheckMatrices BuildBivariateBicycleCheckMatrices(const BivariateBicycleParameters& parameters) {
  ValidateBivariateBicycleParameters(parameters);
  const std::size_t l = parameters.l;
  const std::size_t m = parameters.m;
  const std::size_t blockSize = l * m;

  BivariateBicycleCheckMatrices checks;
  const auto BuildBlock = [&](const std::array<BivariateBicycleTerm, 3>& terms,
                              std::array<std::vector<std::size_t>, 3>& neighbors) {
    Mod2Matrix block = Mod2Matrix::Zero(ToIndex(blockSize), ToIndex(blockSize));
    for (std::size_t term = 0; term < terms.size(); ++term) {
      neighbors[term].resize(blockSize);
      for (std::size_t row = 0; row < blockSize; ++row) {
        const std::size_t column = ((row / m + terms[term].xExponent) % l) * m + (row % m + terms[term].yExponent) % m;
        neighbors[term][row] = column;
        block(ToIndex(row), ToIndex(column)) = 1;
      }
    }
    return block;
  };
  const Mod2Matrix a = BuildBlock(parameters.aTerms, checks.aNeighbors);
  const Mod2Matrix b = BuildBlock(parameters.bTerms, checks.bNeighbors);
  checks.hx = Mod2HStack(a, b);
  checks.hz = Mod2HStack(b.transpose(), a.transpose());

  if (!Mod2Multiply(checks.hx, checks.hz.transpose()).isZero()) {
    throw std::runtime_error("BuildBivariateBicycleCheckMatrices: the X and Z checks do not commute");
  }
  checks.logicalQubitCount = 2 * blockSize - Mod2Rank(checks.hx) - Mod2Rank(checks.hz);
  if (checks.logicalQubitCount == 0) {
    throw std::invalid_argument(
        "BuildBivariateBicycleCheckMatrices: BivariateBicycleCode(" + FormatBivariateBicycleParameters(parameters) +
        ") has no logical qubit");
  }
  return checks;
}

BivariateBicycleLogicalPolynomials FindBivariateBicycleLogicalPolynomials(
    const BivariateBicycleParameters& parameters,
    const BivariateBicycleCheckMatrices& checks) {
  const std::size_t l = parameters.l;
  const std::size_t m = parameters.m;
  const Eigen::Index blockSize = ToIndex(l * m);

  // Hz = [B^T | A^T], so its left half and all of it have the two kernels as right kernels.
  const Mod2Matrix fCandidates = Mod2Nullspace(checks.hz.leftCols(blockSize));  // Bf = 0
  const Mod2Matrix ghCandidates = Mod2Nullspace(checks.hz);  // gB + hA = 0
  const std::vector<std::size_t> ghRows = RowsByWeight(ghCandidates);

  for (const std::size_t fRow : RowsByWeight(fCandidates)) {
    const Mod2Vector f = fCandidates.row(ToIndex(fRow)).transpose();
    const Mod2Matrix fMatrix = BuildBivariateBicyclePolynomialMatrix(f, l, m);
    for (const std::size_t ghRow : ghRows) {
      const Mod2Vector h = ghCandidates.row(ToIndex(ghRow)).tail(blockSize).transpose();
      if (h.isZero()) {
        continue;
      }
      const Mod2Matrix product = Mod2Multiply(fMatrix, BuildBivariateBicyclePolynomialMatrix(h, l, m));
      if (2 * Mod2Rank(product) == checks.logicalQubitCount) {
        return {f, ghCandidates.row(ToIndex(ghRow)).head(blockSize).transpose(), h};
      }
    }
  }
  throw std::runtime_error(
      "FindBivariateBicycleLogicalPolynomials: no polynomials f, g, h reach all " +
      std::to_string(checks.logicalQubitCount) + " logical qubits of BivariateBicycleCode(" +
      FormatBivariateBicycleParameters(parameters) + ")");
}

BivariateBicycleOperatorFamilies BuildBivariateBicycleOperatorFamilies(
    const BivariateBicycleLogicalPolynomials& polynomials,
    const std::size_t l,
    const std::size_t m) {
  const Mod2Matrix f = BuildBivariateBicyclePolynomialMatrix(polynomials.f, l, m);
  const Mod2Matrix g = BuildBivariateBicyclePolynomialMatrix(polynomials.g, l, m);
  const Mod2Matrix h = BuildBivariateBicyclePolynomialMatrix(polynomials.h, l, m);
  const Mod2Matrix zero = Mod2Matrix::Zero(f.rows(), f.cols());
  return {
      Mod2HStack(f, zero),
      Mod2HStack(g, h),
      Mod2HStack(h.transpose(), g.transpose()),
      Mod2HStack(zero, f.transpose()),
      Mod2Multiply(f, h)};
}

std::optional<BivariateBicyclePairing> PairBivariateBicycleOperatorsGreedily(
    const Mod2Matrix& commutation,
    const std::size_t pairCount,
    const std::size_t attempts) {
  std::mt19937_64 engine(BIVARIATE_BICYCLE_PAIRING_SEED);
  std::vector<std::size_t> rowOrder(static_cast<std::size_t>(commutation.rows()));
  for (std::size_t attempt = 0; attempt < attempts; ++attempt) {
    std::iota(rowOrder.begin(), rowOrder.end(), std::size_t{0});
    ShuffleInPlace(rowOrder, engine);

    BivariateBicyclePairing pairing;
    for (const std::size_t row : rowOrder) {
      if (pairing.xRows.size() == pairCount) {
        break;
      }
      const auto Anticommutes = [&commutation](const std::size_t xRow, const std::size_t zRow) {
        return commutation(ToIndex(xRow), ToIndex(zRow)) != 0;
      };
      if (std::ranges::any_of(pairing.zRows, [&](const std::size_t zRow) { return Anticommutes(row, zRow); })) {
        continue;
      }
      std::vector<std::size_t> partners;
      for (std::size_t zRow = 0; zRow < static_cast<std::size_t>(commutation.cols()); ++zRow) {
        if (Anticommutes(row, zRow) &&
            std::ranges::none_of(pairing.xRows, [&](const std::size_t xRow) { return Anticommutes(xRow, zRow); })) {
          partners.push_back(zRow);
        }
      }
      if (!partners.empty()) {
        pairing.xRows.push_back(row);
        pairing.zRows.push_back(partners[DrawIndex(engine, partners.size())]);
      }
    }
    if (pairing.xRows.size() == pairCount) {
      pairing.zCombination = Mod2Identity(pairCount);
      return pairing;
    }
  }
  return std::nullopt;
}

BivariateBicyclePairing PairBivariateBicycleOperatorsByInversion(
    const Mod2Matrix& commutation,
    const std::size_t pairCount) {
  BivariateBicyclePairing pairing;
  pairing.xRows = Mod2PivotRows(commutation);
  if (pairing.xRows.size() < pairCount) {
    throw std::invalid_argument(
        "PairBivariateBicycleOperatorsByInversion: the commutation matrix has rank " +
        std::to_string(pairing.xRows.size()) + ", below the " + std::to_string(pairCount) + " pairs requested");
  }
  pairing.xRows.resize(pairCount);
  const Mod2Matrix chosenColumns = SelectRows(commutation, pairing.xRows).transpose();
  pairing.zRows = Mod2PivotRows(chosenColumns);
  // The selected rows of the transpose form W^T, and (W^T)^-1 = (W^-1)^T.
  pairing.zCombination = Mod2Inverse(SelectRows(chosenColumns, pairing.zRows));
  return pairing;
}

BivariateBicycleLogicalBasis AssembleBivariateBicycleLogicalBasis(
    const BivariateBicycleOperatorFamilies& families,
    const BivariateBicyclePairing& pairing) {
  return {
      Mod2VStack(SelectRows(families.xUnprimed, pairing.xRows), SelectRows(families.xPrimed, pairing.xRows)),
      Mod2VStack(
          Mod2Multiply(pairing.zCombination, SelectRows(families.zUnprimed, pairing.zRows)),
          Mod2Multiply(pairing.zCombination, SelectRows(families.zPrimed, pairing.zRows)))};
}

void ValidateBivariateBicycleLogicalBasis(
    const BivariateBicycleCheckMatrices& checks,
    const BivariateBicycleLogicalBasis& basis) {
  const auto Require = [](const bool condition, const std::string& failure) {
    if (!condition) {
      throw std::runtime_error("ValidateBivariateBicycleLogicalBasis: " + failure);
    }
  };
  const std::size_t k = checks.logicalQubitCount;
  for (const Mod2Matrix& operators : {basis.logicalX, basis.logicalZ}) {
    Require(
        (operators.rows() == ToIndex(k)) && (operators.cols() == checks.hx.cols()),
        "a logical operator matrix does not have one row per logical qubit and one column per data qubit");
  }
  Require(
      Mod2Multiply(checks.hz, basis.logicalX.transpose()).isZero(), "a logical X operator anticommutes with a Z check");
  Require(
      Mod2Multiply(checks.hx, basis.logicalZ.transpose()).isZero(),
      "a logical Z operator anticommutes with an X check");
  Require(
      Mod2Multiply(basis.logicalX, basis.logicalZ.transpose()) == Mod2Identity(k),
      "the logical X and Z operators are not dual");
  Require(
      Mod2Rank(Mod2VStack(checks.hx, basis.logicalX)) == Mod2Rank(checks.hx) + k,
      "the logical X operators are not independent of the X checks and each other");
  Require(
      Mod2Rank(Mod2VStack(checks.hz, basis.logicalZ)) == Mod2Rank(checks.hz) + k,
      "the logical Z operators are not independent of the Z checks and each other");
}

BivariateBicycleLogicalBasis BuildBivariateBicycleLogicalBasis(
    const BivariateBicycleParameters& parameters,
    const BivariateBicycleCheckMatrices& checks) {
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(
      FindBivariateBicycleLogicalPolynomials(parameters, checks), parameters.l, parameters.m);
  const std::size_t pairCount = checks.logicalQubitCount / 2;
  std::optional<BivariateBicyclePairing> pairing =
      PairBivariateBicycleOperatorsGreedily(families.commutation, pairCount);
  if (!pairing.has_value()) {
    pairing = PairBivariateBicycleOperatorsByInversion(families.commutation, pairCount);
  }
  BivariateBicycleLogicalBasis basis = AssembleBivariateBicycleLogicalBasis(families, *pairing);
  ValidateBivariateBicycleLogicalBasis(checks, basis);
  return basis;
}

std::uint64_t HashBivariateBicycleLogicalBasis(const BivariateBicycleLogicalBasis& basis) {
  std::uint64_t hash = FNV1A_64_OFFSET_BASIS;
  for (const Mod2Matrix* operators : {&basis.logicalX, &basis.logicalZ}) {
    hash = HashFnv1a64Word(static_cast<std::uint64_t>(operators->rows()), hash);
    hash = HashFnv1a64Word(static_cast<std::uint64_t>(operators->cols()), hash);
    for (Eigen::Index row = 0; row < operators->rows(); ++row) {
      for (Eigen::Index column = 0; column < operators->cols(); ++column) {
        hash = HashFnv1a64Word((*operators)(row, column), hash);
      }
    }
  }
  return hash;
}

BivariateBicycleCode::BivariateBicycleCode(const std::string& encodingArgs)
    : ErrorCorrectionCodeBase(
          ConstructParameterizedIdentifier("BivariateBicycleCode", NormalizeArgumentFormat(encodingArgs))) {
  std::tie(parameters, configuredRounds) = ParseEncodingArguments(encodingArgs);
  checks = BuildBivariateBicycleCheckMatrices(parameters);
  logicalBasis = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const std::uint16_t distance =
      CheckedIntegerCast<std::uint16_t>(parameters.distance, "BivariateBicycleCode distance");
  codeDistances = {{'X', distance}, {'Z', distance}};
  supportedDecoderIdentifiers = {"BPOSD"};
  distancePreservingDecoderIdentifiers = {"BPOSD"};
}

std::string BivariateBicycleCode::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const auto [parsedParameters, rounds] = ParseEncodingArguments(encodingArgs);
  std::string canonical = FormatBivariateBicycleParameters(parsedParameters);
  if (rounds != parsedParameters.distance) {
    canonical += "|" + std::to_string(rounds);
  }
  return canonical;
}

void BivariateBicycleCode::Setup(Noise& noise) {
  (void)(noise);
  if (logicalQubits.size() != checks.logicalQubitCount) {
    const std::string expected = std::to_string(checks.logicalQubitCount);
    throw std::invalid_argument(
        "BivariateBicycleCode::Setup: " + GetEncodingIdentifier() + " has " + expected +
        " logical qubits, but the circuit uses " + std::to_string(logicalQubits.size()) + "; use k=" + expected +
        " in Memory");
  }
  if (noisyInitalization || noisyObservables) {
    throw std::invalid_argument("BivariateBicycleCode::Setup: noisy logical preparation and readout are not supported");
  }
  for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
    (void)(initialization);
    for (const auto& [observable, circuitIdentifier] : observableConfigs) {
      if (!observable.second.empty()) {
        throw std::invalid_argument(
            "BivariateBicycleCode::Setup: only fidelity readout is supported, but " + circuitIdentifier +
            " requests a Pauli observable");
      }
    }
  }

  encodedQubitCount = static_cast<std::uint64_t>(4 * parameters.l * parameters.m);
}

CircuitLayout BivariateBicycleCode::BuildStatePreparationCircuit(const PauliEigenstate& initialization) const {
  const std::size_t blockSize = parameters.l * parameters.m;
  std::vector<std::pair<char, bool>> targets(checks.logicalQubitCount, {'Z', true});
  std::vector<std::size_t> xRows;
  for (std::size_t row = 0; row < logicalQubits.size(); ++row) {
    const auto target = initialization.find(logicalQubits[row]);
    if (target == initialization.end()) {
      continue;
    }
    const char axis = target->second.first;
    if ((axis != 'X') && (axis != 'Y') && (axis != 'Z')) {
      throw std::invalid_argument("BivariateBicycleCode::BuildStatePreparationCircuit: axis must be X, Y or Z");
    }
    targets[row] = target->second;
    if (axis != 'Z') {
      xRows.push_back(row);
    }
  }
  std::vector<std::pair<std::string, std::vector<QubitCoordinates>>> gates;

  // The all-zero state has every Z check and logical Z at +1. In the reduced matrix no other row contains the pivot
  // of a row, so each Hadamard and its CNOTs set one X operator to +1 and keep the others. The Z operators that
  // commute with all rows keep their value.
  const Mod2RowEchelonResult xOperators =
      Mod2RowEchelon(Mod2VStack(checks.hx, SelectRows(logicalBasis.logicalX, xRows)), true);
  for (std::size_t row = 0; row < xOperators.rank; ++row) {
    // The pivot is the first one of its row.
    const std::vector<QubitCoordinates> support = GetOperatorSupport(xOperators.echelon, row, blockSize);
    gates.push_back({"H", {support.front()}});
    for (std::size_t index = 1; index < support.size(); ++index) {
      gates.push_back({"CNOT", {support.front(), support[index]}});
    }
  }

  for (std::size_t row = 0; row < targets.size(); ++row) {
    const auto [axis, plusEigen] = targets[row];
    if (axis == 'Y') {
      // Logical S: a phase i where the parity of the logical Z support is odd maps logical X to Y = i X Z.
      const std::vector<QubitCoordinates> support = GetOperatorSupport(logicalBasis.logicalZ, row, blockSize);
      for (std::size_t index = 1; index < support.size(); ++index) {
        gates.push_back({"CNOT", {support[index], support.front()}});
      }
      gates.push_back({"S", {support.front()}});
      for (std::size_t index = support.size() - 1; index > 0; --index) {
        gates.push_back({"CNOT", {support[index], support.front()}});
      }
    }
    if (!plusEigen) {
      const bool flipWithX = (axis == 'Z');
      const Mod2Matrix& flipOperators = (flipWithX ? logicalBasis.logicalX : logicalBasis.logicalZ);
      for (const QubitCoordinates& qubit : GetOperatorSupport(flipOperators, row, blockSize)) {
        gates.push_back({flipWithX ? "X" : "Z", {qubit}});
      }
    }
  }
  return ScheduleGates(gates);
}

Simulator BivariateBicycleCode::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  (void)(noise);
  Simulator encodedState(simulatorIdentifier, encodedQubitCount);
  if (preparationRecord) {
    encodedState().SetExecutionRecord(preparationRecord);
  }
  encodedState().Evolve(BuildStatePreparationCircuit(initializationState));
  return encodedState;
}

PauliOperator BivariateBicycleCode::EncodeObservable(const PauliOperator& observable) const {
  const std::size_t blockSize = parameters.l * parameters.m;
  PauliOperator encoded{observable.first, {}};
  for (const auto& [logicalQubit, axis] : observable.second) {
    if ((axis != 'X') && (axis != 'Y') && (axis != 'Z')) {
      throw std::invalid_argument("BivariateBicycleCode::EncodeObservable: axis must be X, Y or Z");
    }
    const std::size_t row = logicalQubitID.at(logicalQubit);
    PauliOperator logical{false, {}};
    if (axis != 'Z') {
      for (const QubitCoordinates& qubit : GetOperatorSupport(logicalBasis.logicalX, row, blockSize)) {
        logical.second[qubit] = 'X';
      }
    }
    std::size_t overlap = 0;
    if (axis != 'X') {
      for (const QubitCoordinates& qubit : GetOperatorSupport(logicalBasis.logicalZ, row, blockSize)) {
        const bool hasX = logical.second.contains(qubit);
        logical.second[qubit] = (hasX ? 'Y' : 'Z');
        overlap += (hasX ? 1 : 0);
      }
    }
    // Logical Y is i X Z, and X Z = -i Y on each of the w shared qubits. As w is odd, i (-i)^w = (-1)^((w - 1) / 2).
    logical.first = (overlap % 4 == 3);
    encoded = MultiplyPauliOperators(encoded, logical);
  }
  return encoded;
}

std::string BivariateBicycleCode::GetCalibrationModelTag() const {
  return std::to_string(HashBivariateBicycleLogicalBasis(logicalBasis));
}

std::unique_ptr<EncodingBase> BivariateBicycleCode::Clone() const {
  return std::make_unique<BivariateBicycleCode>(*this);
}

std::unordered_map<std::string, double> BivariateBicycleCode::DecodeObservableExpectations(
    Decoding&,
    const Simulator&,
    const PauliEigenstate&,
    const PauliOperator&) {
  throw std::logic_error("BivariateBicycleCode::DecodeObservableExpectations: only fidelity readout is supported");
}

// The methods below only make the class linkable until their bodies are written.
void BivariateBicycleCode::EncodeCircuit(Noise&) {
  throw std::logic_error("BivariateBicycleCode::EncodeCircuit: not implemented yet");
}

std::unordered_map<std::string, QubitOutcomes> BivariateBicycleCode::DecodeLogicalRegisters(
    Decoding&,
    const Simulator&,
    const PauliOperator&,
    const PauliEigenstate&) {
  throw std::logic_error("BivariateBicycleCode::DecodeLogicalRegisters: not implemented yet");
}

std::vector<Detector> BivariateBicycleCode::ExtractDetectorFlips(const Simulator&) const {
  throw std::logic_error("BivariateBicycleCode::ExtractDetectorFlips: not implemented yet");
}

QubitPauliCorrections BivariateBicycleCode::ExtractObservableFlips(const Simulator&, const PauliEigenstate&) const {
  throw std::logic_error("BivariateBicycleCode::ExtractObservableFlips: not implemented yet");
}
