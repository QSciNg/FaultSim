////////////////////////////////////////////////////////////
/// @file BPOSD.cpp
/// @brief Implements belief propagation with ordered statistics decoding (BP-OSD).
///
/// Builds the decoding matrix and the logical correction matrix for X errors and for Z errors, merges faults with the
/// same effect, and computes the column probabilities from the active noise.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "BPOSD.hpp"

#include <Simulation/Encoding/EncodingBase.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

////////////////////////////////////////////////////////////
/// @brief Qubits and rounds of a detector in a fixed order, for lookups.
////////////////////////////////////////////////////////////
using BPOSDDetectorKey = std::map<QubitCoordinates, std::vector<std::uint64_t>>;

////////////////////////////////////////////////////////////
/// @brief Adds a row to a column modulo 2.
///
/// @param rows Rows of the column with a 1.
/// @param row Row to flip.
////////////////////////////////////////////////////////////
static void FlipRow(std::set<std::size_t>& rows, const std::size_t row) {
  if (!rows.erase(row)) {
    rows.insert(row);
  }
}

////////////////////////////////////////////////////////////
/// @brief Builds a sparse binary matrix from the rows of its ones.
///
/// @param rowCount Number of rows.
/// @param columnRows Rows with a 1 in each column, without repeats.
/// @return Compressed matrix with one column per entry of @p columnRows.
/// @throws std::overflow_error If an index does not fit the index type of the matrix.
////////////////////////////////////////////////////////////
static BPOSDSparseMatrix BuildSparseMatrix(
    const std::size_t rowCount,
    const std::vector<std::vector<std::size_t>>& columnRows) {
  using Index = BPOSDSparseMatrix::StorageIndex;
  std::vector<Eigen::Triplet<std::uint8_t, Index>> ones;
  for (std::size_t column = 0; column < columnRows.size(); ++column) {
    for (const std::size_t row : columnRows[column]) {
      ones.emplace_back(
          CheckedIntegerCast<Index>(row, "BPOSD matrix row"),
          CheckedIntegerCast<Index>(column, "BPOSD matrix column"),
          std::uint8_t{1});
    }
  }
  BPOSDSparseMatrix matrix(
      CheckedIntegerCast<Index>(rowCount, "BPOSD matrix row count"),
      CheckedIntegerCast<Index>(columnRows.size(), "BPOSD matrix column count"));
  matrix.setFromTriplets(ones.begin(), ones.end());
  return matrix;
}

////////////////////////////////////////////////////////////
/// @brief Collects the detectors that the faults fire.
///
/// @param faultEvents Faults and their outcomes.
/// @return Detectors in order of appearance. A detector can appear more than once.
////////////////////////////////////////////////////////////
static std::vector<Detector> CollectDetectors(const std::vector<FaultEvent>& faultEvents) {
  std::vector<Detector> detectors;
  for (const FaultEvent& event : faultEvents) {
    if (event.synthetic) {
      continue;
    }
    for (const FaultOutcome& outcome : event.outcomes) {
      detectors.insert(detectors.end(), outcome.detectors.begin(), outcome.detectors.end());
    }
  }
  return detectors;
}

BPOSD::BPOSD(const EncodingBase& encoding, const Noise& noise, const std::string& circuitIdentifier) {
  const auto* code = dynamic_cast<const ErrorCorrectionCodeBase*>(&encoding);
  if (code == nullptr) {
    throw std::invalid_argument("BPOSD::BPOSD: the encoding must be an error-correction code.");
  }
  // This check comes first because the calibration can take minutes.
  for (const auto& [initialization, observable, identifier] :
       ResolveFaultOutcomeCacheContexts(encoding, circuitIdentifier, false)) {
    (void)(identifier);
    const bool preparesY = std::any_of(
        initialization.begin(), initialization.end(), [](const auto& state) { return state.second.first == 'Y'; });
    const bool measuresY = std::any_of(
        observable.second.begin(), observable.second.end(), [](const auto& factor) { return factor.second == 'Y'; });
    if (preparesY || measuresY) {
      throw std::invalid_argument("BPOSD::BPOSD: logical qubits must be prepared and measured in X or Z, not Y.");
    }
  }
  matrices = BuildMatrices(code->GetFaultOutcomes(noise, circuitIdentifier), code->GetRegisteredDetectors());
  ComputeColumnProbabilities(noise);
}

BPOSD::BPOSD(const std::vector<FaultEvent>& faultEvents, const Noise& noise)
    : matrices(BuildMatrices(faultEvents, CollectDetectors(faultEvents))) {
  ComputeColumnProbabilities(noise);
}

QubitPauliCorrections BPOSD::Decode(const std::vector<Detector>& defects) {
  (void)(defects);
  throw std::logic_error("BPOSD::Decode: not implemented.");
}

std::unique_ptr<DecoderBase> BPOSD::Clone() const {
  return std::make_unique<BPOSD>(*this);
}

void BPOSD::RefreshDecoderWeights(const Noise& noise) {
  ComputeColumnProbabilities(noise);
}

std::shared_ptr<const BPOSDMatrices> BPOSD::BuildMatrices(
    const std::vector<FaultEvent>& faultEvents,
    const std::vector<Detector>& detectors) {
  auto result = std::make_shared<BPOSDMatrices>();
  result->errorTypes.resize(2);
  result->errorTypes[0].detectorFamily = DetectorFamily::Z_CHECK;
  result->errorTypes[0].correctionLetter = 'X';
  result->errorTypes[1].detectorFamily = DetectorFamily::X_CHECK;
  result->errorTypes[1].correctionLetter = 'Z';

  std::vector<const FaultOutcome*> sources;
  for (const FaultEvent& event : faultEvents) {
    if (event.synthetic) {
      continue;
    }
    for (const FaultOutcome& outcome : event.outcomes) {
      for (const auto& [logicalQubit, letters] : outcome.observables) {
        (void)(logicalQubit);
        if (!std::all_of(letters.begin(), letters.end(), [](const char c) { return (c == 'X') || (c == 'Z'); })) {
          throw std::invalid_argument("BPOSD::BuildMatrices: logical flips must be X or Z.");
        }
      }
      DecoderColumnDescriptor descriptor;
      descriptor.circuitLocation = event.circuitLocation;
      descriptor.operationLabel = event.faultOperationType;
      descriptor.branchId = outcome.branchId;
      descriptor.outcomeProbability = outcome.probability;
      result->outcomeDescriptors.push_back(std::move(descriptor));
      sources.push_back(&outcome);
    }
  }
  for (const Detector& detector : detectors) {
    if ((detector.family != DetectorFamily::X_CHECK) && (detector.family != DetectorFamily::Z_CHECK)) {
      throw std::invalid_argument("BPOSD::BuildMatrices: every detector must belong to an X check or a Z check.");
    }
  }

  for (BPOSDErrorTypeMatrices& errorType : result->errorTypes) {
    std::map<BPOSDDetectorKey, std::size_t> detectorRows;
    for (const Detector& detector : detectors) {
      if ((detector.family == errorType.detectorFamily) &&
          detectorRows.emplace(BPOSDDetectorKey(detector.begin(), detector.end()), errorType.rowDetectors.size())
              .second) {
        errorType.rowDetectors.push_back(detector);
      }
    }

    std::map<QubitCoordinates, std::size_t> logicalRows;
    for (const FaultOutcome* outcome : sources) {
      for (const auto& [logicalQubit, letters] : outcome->observables) {
        if (std::find(letters.begin(), letters.end(), errorType.correctionLetter) != letters.end()) {
          logicalRows.emplace(logicalQubit, 0);
        }
      }
    }
    for (auto& [logicalQubit, row] : logicalRows) {
      row = errorType.rowLogicalQubits.size();
      errorType.rowLogicalQubits.push_back(logicalQubit);
    }
    if (errorType.rowLogicalQubits.empty()) {
      errorType.decodingMatrix = BuildSparseMatrix(errorType.rowDetectors.size(), {});
      continue;
    }

    // Outcomes with the same detectors but different logical flips stay in separate columns. Merging them would lose
    // the information about which correction to apply.
    std::map<std::pair<std::vector<std::size_t>, std::vector<std::size_t>>, std::size_t> columns;
    std::vector<std::vector<std::size_t>> columnDetectorRows;
    std::vector<std::vector<std::size_t>> columnLogicalRows;
    for (std::size_t index = 0; index < sources.size(); ++index) {
      std::set<std::size_t> firedRows;
      for (const Detector& detector : sources[index]->detectors) {
        if (detector.family != errorType.detectorFamily) {
          continue;
        }
        const auto row = detectorRows.find(BPOSDDetectorKey(detector.begin(), detector.end()));
        if (row == detectorRows.end()) {
          throw std::runtime_error("BPOSD::BuildMatrices: a fault fires a detector that is not registered.");
        }
        FlipRow(firedRows, row->second);
      }
      if (firedRows.empty()) {
        continue;
      }
      std::set<std::size_t> flippedRows;
      for (const auto& [logicalQubit, letters] : sources[index]->observables) {
        for (const char letter : letters) {
          if (letter == errorType.correctionLetter) {
            FlipRow(flippedRows, logicalRows.at(logicalQubit));
          }
        }
      }
      const auto [column, isNew] = columns.try_emplace(
          {{firedRows.begin(), firedRows.end()}, {flippedRows.begin(), flippedRows.end()}}, columns.size());
      if (isNew) {
        columnDetectorRows.push_back(column->first.first);
        columnLogicalRows.push_back(column->first.second);
        errorType.columnOutcomes.emplace_back();
      }
      errorType.columnOutcomes[column->second].push_back(index);
    }
    errorType.decodingMatrix = BuildSparseMatrix(errorType.rowDetectors.size(), columnDetectorRows);
    errorType.logicalCorrectionMatrix = BuildSparseMatrix(errorType.rowLogicalQubits.size(), columnLogicalRows);
  }
  return result;
}

void BPOSD::ComputeColumnProbabilities(const Noise& noise) {
  const DecoderFaultProbabilityContext context =
      BuildDecoderFaultProbabilities(noise, DecoderFaultModelMode::ADAPTIVE, matrices->outcomeDescriptors);
  if (!context.topologyCoversActiveLocalization) {
    throw std::runtime_error("BPOSD::ComputeColumnProbabilities: the noise has a fault that was not calibrated.");
  }
  std::vector<double> outcomeProbabilities;
  outcomeProbabilities.reserve(matrices->outcomeDescriptors.size());
  for (const DecoderColumnDescriptor& outcome : matrices->outcomeDescriptors) {
    outcomeProbabilities.push_back(ResolveDecoderColumnProbability(outcome, context));
  }

  columnProbabilities.assign(matrices->errorTypes.size(), {});
  for (std::size_t index = 0; index < matrices->errorTypes.size(); ++index) {
    for (const std::vector<std::size_t>& merged : matrices->errorTypes[index].columnOutcomes) {
      columnProbabilities[index].push_back(
          std::clamp(
              MergeDecoderColumnProbabilities(merged, outcomeProbabilities, matrices->outcomeDescriptors),
              BPOSD_PROBABILITY_MARGIN,
              1.0 - BPOSD_PROBABILITY_MARGIN));
    }
  }
}
