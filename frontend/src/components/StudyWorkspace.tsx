import type {
  DatasetDetail,
  DatasetSummary,
  GoalDefinition,
  RunDetail,
  RunSummary,
  SplitPolicy,
  SplitPreview,
  StudyComparison,
  StudyDetail,
  StudySummary,
} from "../types";
import { DatasetManager } from "./DatasetManager";
import { RawExportPanel } from "./RawExportPanel";
import { RunHistory } from "./RunHistory";
import { RunManifestPanel } from "./RunManifestPanel";
import { SplitManager } from "./SplitManager";
import { StudyBuilder } from "./StudyBuilder";
import { StudyComparisonView } from "./StudyComparisonView";
import { StudyHistory } from "./StudyHistory";
import { StudyResultsView } from "./StudyResultsView";
import { StudyRunner } from "./StudyRunner";

interface Props {
  goals: GoalDefinition[];
  datasets: DatasetSummary[];
  selectedDataset: DatasetDetail | null;
  datasetDraftName: string;
  datasetDraftDescription: string;
  studies: StudySummary[];
  selectedStudy: StudyDetail | null;
  runs: RunSummary[];
  selectedRun: RunDetail | null;
  latestRuns: RunDetail[];
  splitPolicy: SplitPolicy;
  splitPreview: SplitPreview | null;
  goalId: string;
  strategy: "grid" | "random" | "bayesian";
  maxTrials: number;
  comparisonLeftId: string;
  comparisonRightId: string;
  comparisons: StudyComparison[];
  busy: boolean;
  onDatasetDraftNameChange: (value: string) => void;
  onDatasetDraftDescriptionChange: (value: string) => void;
  onSelectDataset: (id: string) => void;
  onCreateDatasetFromCurrent: () => void;
  onRefreshDatasets: () => void;
  onSplitPolicyChange: (patch: Partial<SplitPolicy>) => void;
  onPreviewSplit: () => void;
  onGoalChange: (value: string) => void;
  onStrategyChange: (value: "grid" | "random" | "bayesian") => void;
  onMaxTrialsChange: (value: number) => void;
  onCreateStudy: () => void;
  onRefreshStudies: () => void;
  onSelectStudy: (id: string) => void;
  onRunStudy: () => void;
  onSelectRun: (id: string) => void;
  onComparisonLeftChange: (value: string) => void;
  onComparisonRightChange: (value: string) => void;
  onCompareRuns: () => void;
  onExportRun: (format: "json" | "csv" | "parquet") => void;
}

export function StudyWorkspace(props: Props) {
  return (
    <div className="optimize-grid">
      <div className="optimize-controls">
        <DatasetManager
          items={props.datasets}
          selected={props.selectedDataset}
          busy={props.busy}
          draftName={props.datasetDraftName}
          draftDescription={props.datasetDraftDescription}
          onDraftNameChange={props.onDatasetDraftNameChange}
          onDraftDescriptionChange={props.onDatasetDraftDescriptionChange}
          onSelect={props.onSelectDataset}
          onCreateFromCurrent={props.onCreateDatasetFromCurrent}
          onRefresh={props.onRefreshDatasets}
        />
        <SplitManager
          policy={props.splitPolicy}
          preview={props.splitPreview}
          busy={props.busy}
          onPolicyChange={props.onSplitPolicyChange}
          onPreview={props.onPreviewSplit}
        />
        <StudyBuilder
          goals={props.goals}
          selectedStudy={props.selectedStudy}
          selectedDatasetId={props.selectedDataset?.id ?? ""}
          goalId={props.goalId}
          strategy={props.strategy}
          splitPolicy={props.splitPolicy}
          maxTrials={props.maxTrials}
          busy={props.busy}
          onGoalChange={props.onGoalChange}
          onStrategyChange={props.onStrategyChange}
          onMaxTrialsChange={props.onMaxTrialsChange}
          onCreate={props.onCreateStudy}
        />
        <StudyRunner study={props.selectedStudy} latestRuns={props.latestRuns} busy={props.busy} onRun={props.onRunStudy} />
        <RawExportPanel runId={props.selectedRun?.id ?? null} busy={props.busy} onExport={props.onExportRun} />
      </div>
      <div className="optimize-results">
        <StudyHistory
          items={props.studies}
          selected={props.selectedStudy}
          busy={props.busy}
          onRefresh={props.onRefreshStudies}
          onSelect={props.onSelectStudy}
        />
        <RunHistory items={props.runs} selected={props.selectedRun} busy={props.busy} onSelect={props.onSelectRun} />
        <RunManifestPanel run={props.selectedRun} />
        <StudyResultsView run={props.selectedRun} />
        <StudyComparisonView
          runs={props.runs}
          leftRunId={props.comparisonLeftId}
          rightRunId={props.comparisonRightId}
          comparisons={props.comparisons}
          busy={props.busy}
          onLeftChange={props.onComparisonLeftChange}
          onRightChange={props.onComparisonRightChange}
          onCompare={props.onCompareRuns}
        />
      </div>
    </div>
  );
}
