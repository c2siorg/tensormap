import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

export interface AdvancedTrainingConfig {
  lr: string;
  seed: string;
  earlyStopping: boolean;
  earlyStoppingPatience: string;
  earlyStoppingMinDelta: string;
  earlyStoppingRestoreBestWeights: boolean;
  earlyStoppingMonitor: string;
  reduceLrOnPlateau: boolean;
  reduceLrPatience: string;
  reduceLrFactor: string;
  reduceLrMinLr: string;
  reduceLrMonitor: string;
}

export const defaultAdvancedTrainingConfig: AdvancedTrainingConfig = {
  lr: "",
  seed: "",
  earlyStopping: false,
  earlyStoppingPatience: "5",
  earlyStoppingMinDelta: "0.001",
  earlyStoppingRestoreBestWeights: true,
  earlyStoppingMonitor: "val_loss",
  reduceLrOnPlateau: false,
  reduceLrPatience: "2",
  reduceLrFactor: "0.5",
  reduceLrMinLr: "0.000001",
  reduceLrMonitor: "val_loss",
};

export function trainingMonitors(metric: string, split: string) {
  const names = metric ? ["loss", metric] : ["loss"];
  return Number(split) > 0 && Number(split) < 1
    ? [...names.map((name) => `val_${name}`), ...names]
    : names;
}

export function validateAdvancedTraining(value: AdvancedTrainingConfig): Record<string, string> {
  const errors: Record<string, string> = {};
  const lr = value.lr.trim();

  if (lr !== "" && (!Number.isFinite(Number(lr)) || Number(lr) <= 0)) {
    errors.lr = "Learning rate must be greater than 0.";
  }

  const seed = value.seed.trim();
  if (seed !== "") {
    const parsedSeed = Number(seed);
    if (!Number.isInteger(parsedSeed) || parsedSeed < 0 || parsedSeed > 4294967295) {
      errors.seed = "Random seed must be a whole number between 0 and 4294967295.";
    }
  }

  if (value.earlyStopping) {
    const patience = Number(value.earlyStoppingPatience);
    if (!Number.isInteger(patience) || patience < 1) {
      errors.earlyStoppingPatience = "Patience must be a whole number of at least 1.";
    }
    const minDelta = Number(value.earlyStoppingMinDelta);
    if (value.earlyStoppingMinDelta.trim() === "" || !Number.isFinite(minDelta) || minDelta < 0) {
      errors.earlyStoppingMinDelta = "Min delta must be 0 or greater.";
    }
  }

  if (value.reduceLrOnPlateau) {
    const patience = Number(value.reduceLrPatience);
    if (!Number.isInteger(patience) || patience < 1) {
      errors.reduceLrPatience = "Patience must be a whole number of at least 1.";
    }
    const factor = Number(value.reduceLrFactor);
    if (
      value.reduceLrFactor.trim() === "" ||
      !Number.isFinite(factor) ||
      factor <= 0 ||
      factor >= 1
    ) {
      errors.reduceLrFactor = "Factor must be between 0 and 1.";
    }
    const minLr = Number(value.reduceLrMinLr);
    if (value.reduceLrMinLr.trim() === "" || !Number.isFinite(minLr) || minLr < 0) {
      errors.reduceLrMinLr = "Min learning rate must be 0 or greater.";
    }
  }

  return errors;
}

export function buildAdvancedTrainingPayload(
  value: AdvancedTrainingConfig,
): Record<string, unknown> {
  const payload: Record<string, unknown> = {};

  if (value.lr.trim() !== "") payload.lr = Number(value.lr);
  if (value.seed.trim() !== "") payload.seed = Number(value.seed);

  if (value.earlyStopping) {
    payload.early_stopping = true;
    payload.early_stopping_patience = Number(value.earlyStoppingPatience);
    payload.early_stopping_min_delta = Number(value.earlyStoppingMinDelta);
    payload.early_stopping_restore_best_weights = value.earlyStoppingRestoreBestWeights;
    payload.early_stopping_monitor = value.earlyStoppingMonitor;
  }

  if (value.reduceLrOnPlateau) {
    payload.reduce_lr_on_plateau = true;
    payload.reduce_lr_patience = Number(value.reduceLrPatience);
    payload.reduce_lr_factor = Number(value.reduceLrFactor);
    payload.reduce_lr_min_lr = Number(value.reduceLrMinLr);
    payload.reduce_lr_monitor = value.reduceLrMonitor;
  }

  return payload;
}

interface AdvancedTrainingSettingsProps {
  monitors: string[];
  value: AdvancedTrainingConfig;
  errors: Record<string, string>;
  onChange: (patch: Partial<AdvancedTrainingConfig>) => void;
}

export default function AdvancedTrainingSettings({
  monitors,
  value,
  errors,
  onChange,
}: AdvancedTrainingSettingsProps) {
  return (
    <section className="mt-6 space-y-3 rounded-md border p-4" aria-labelledby="advanced-training">
      <h3 id="advanced-training" className="text-sm font-semibold">
        Advanced Training
      </h3>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <div className="space-y-1">
          <Label htmlFor="training-lr">Learning rate</Label>
          <Input
            id="training-lr"
            type="number"
            min="0"
            step="any"
            placeholder="Use optimizer default"
            value={value.lr}
            onChange={(event) => onChange({ lr: event.target.value })}
          />
          {errors.lr && <p className="text-sm text-red-500">{errors.lr}</p>}
        </div>

        <div className="space-y-1">
          <Label htmlFor="training-seed">Random seed</Label>
          <Input
            id="training-seed"
            type="number"
            min="0"
            step="1"
            placeholder="Default (42 / 123)"
            value={value.seed}
            onChange={(event) => onChange({ seed: event.target.value })}
          />
          {errors.seed && <p className="text-sm text-red-500">{errors.seed}</p>}
        </div>
      </div>

      <div className="space-y-2">
        <div className="flex items-center gap-2">
          <Checkbox
            id="early-stopping"
            checked={value.earlyStopping}
            onCheckedChange={(checked) => onChange({ earlyStopping: checked })}
          />
          <Label htmlFor="early-stopping">Early stopping</Label>
        </div>
        {value.earlyStopping && (
          <div className="grid grid-cols-1 gap-3 pl-6 md:grid-cols-2">
            <div className="space-y-1">
              <Label htmlFor="early-patience">Patience</Label>
              <Input
                id="early-patience"
                type="number"
                min="1"
                step="1"
                value={value.earlyStoppingPatience}
                onChange={(event) => onChange({ earlyStoppingPatience: event.target.value })}
              />
              {errors.earlyStoppingPatience && (
                <p className="text-sm text-red-500">{errors.earlyStoppingPatience}</p>
              )}
            </div>
            <div className="space-y-1">
              <Label htmlFor="early-min-delta">Min delta</Label>
              <Input
                id="early-min-delta"
                type="number"
                min="0"
                step="any"
                value={value.earlyStoppingMinDelta}
                onChange={(event) => onChange({ earlyStoppingMinDelta: event.target.value })}
              />
              {errors.earlyStoppingMinDelta && (
                <p className="text-sm text-red-500">{errors.earlyStoppingMinDelta}</p>
              )}
            </div>
            <div className="space-y-1">
              <Label>Early stopping monitor</Label>
              <Select
                value={value.earlyStoppingMonitor}
                onValueChange={(monitor) => onChange({ earlyStoppingMonitor: monitor })}
              >
                <SelectTrigger aria-label="Early stopping monitor">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {monitors.map((monitor) => (
                    <SelectItem key={monitor} value={monitor}>
                      {monitor}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="flex items-center gap-2 pt-6">
              <Checkbox
                id="early-restore"
                checked={value.earlyStoppingRestoreBestWeights}
                onCheckedChange={(checked) =>
                  onChange({ earlyStoppingRestoreBestWeights: checked })
                }
              />
              <Label htmlFor="early-restore">Restore best weights</Label>
            </div>
          </div>
        )}
      </div>

      <div className="space-y-2">
        <div className="flex items-center gap-2">
          <Checkbox
            id="reduce-lr"
            checked={value.reduceLrOnPlateau}
            onCheckedChange={(checked) => onChange({ reduceLrOnPlateau: checked })}
          />
          <Label htmlFor="reduce-lr">Reduce learning rate on plateau</Label>
        </div>
        {value.reduceLrOnPlateau && (
          <div className="grid grid-cols-1 gap-3 pl-6 md:grid-cols-2">
            <div className="space-y-1">
              <Label htmlFor="reduce-patience">Patience</Label>
              <Input
                id="reduce-patience"
                type="number"
                min="1"
                step="1"
                value={value.reduceLrPatience}
                onChange={(event) => onChange({ reduceLrPatience: event.target.value })}
              />
              {errors.reduceLrPatience && (
                <p className="text-sm text-red-500">{errors.reduceLrPatience}</p>
              )}
            </div>
            <div className="space-y-1">
              <Label htmlFor="reduce-factor">Factor</Label>
              <Input
                id="reduce-factor"
                type="number"
                min="0"
                max="1"
                step="any"
                value={value.reduceLrFactor}
                onChange={(event) => onChange({ reduceLrFactor: event.target.value })}
              />
              {errors.reduceLrFactor && (
                <p className="text-sm text-red-500">{errors.reduceLrFactor}</p>
              )}
            </div>
            <div className="space-y-1">
              <Label htmlFor="reduce-min-lr">Min learning rate</Label>
              <Input
                id="reduce-min-lr"
                type="number"
                min="0"
                step="any"
                value={value.reduceLrMinLr}
                onChange={(event) => onChange({ reduceLrMinLr: event.target.value })}
              />
              {errors.reduceLrMinLr && (
                <p className="text-sm text-red-500">{errors.reduceLrMinLr}</p>
              )}
            </div>
            <div className="space-y-1">
              <Label>LR scheduler monitor</Label>
              <Select
                value={value.reduceLrMonitor}
                onValueChange={(monitor) => onChange({ reduceLrMonitor: monitor })}
              >
                <SelectTrigger aria-label="LR scheduler monitor">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {monitors.map((monitor) => (
                    <SelectItem key={monitor} value={monitor}>
                      {monitor}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
