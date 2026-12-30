import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import AdvancedTrainingSettings, {
  buildAdvancedTrainingPayload,
  defaultAdvancedTrainingConfig,
  validateAdvancedTraining,
} from "../AdvancedTrainingSettings";

describe("AdvancedTrainingSettings", () => {
  it("builds no overrides until a control is used", () => {
    expect(buildAdvancedTrainingPayload(defaultAdvancedTrainingConfig)).toEqual({});
  });

  it("builds the enabled early-stopping and LR payload", () => {
    expect(
      buildAdvancedTrainingPayload({
        ...defaultAdvancedTrainingConfig,
        lr: "0.01",
        earlyStopping: true,
        earlyStoppingPatience: "2",
        earlyStoppingMinDelta: "0.0001",
        reduceLrOnPlateau: true,
        reduceLrPatience: "3",
        reduceLrFactor: "0.25",
        reduceLrMinLr: "0.00001",
      }),
    ).toEqual({
      lr: 0.01,
      early_stopping: true,
      early_stopping_patience: 2,
      early_stopping_min_delta: 0.0001,
      early_stopping_restore_best_weights: true,
      early_stopping_monitor: "val_loss",
      reduce_lr_on_plateau: true,
      reduce_lr_patience: 3,
      reduce_lr_factor: 0.25,
      reduce_lr_min_lr: 0.00001,
      reduce_lr_monitor: "val_loss",
    });
  });

  it("rejects an invalid LR factor and non-positive learning rate", () => {
    const errors = validateAdvancedTraining({
      ...defaultAdvancedTrainingConfig,
      lr: "0",
      reduceLrOnPlateau: true,
      reduceLrFactor: "1.5",
    });

    expect(errors.lr).toBeDefined();
    expect(errors.reduceLrFactor).toBeDefined();
  });

  it("validates and includes non-negative integer random seed in payload", () => {
    expect(
      buildAdvancedTrainingPayload({
        ...defaultAdvancedTrainingConfig,
        seed: "0",
      }),
    ).toEqual({ seed: 0 });

    const invalid = validateAdvancedTraining({
      ...defaultAdvancedTrainingConfig,
      seed: "-1",
    });
    expect(invalid.seed).toBeDefined();

    const nonInt = validateAdvancedTraining({
      ...defaultAdvancedTrainingConfig,
      seed: "1.5",
    });
    expect(nonInt.seed).toBeDefined();
  });

  it("reveals the early-stopping fields when enabled", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(
      <AdvancedTrainingSettings
        monitors={["loss"]}
        value={defaultAdvancedTrainingConfig}
        errors={{}}
        onChange={onChange}
      />,
    );

    await user.click(screen.getByLabelText("Early stopping"));

    expect(onChange).toHaveBeenCalledWith({ earlyStopping: true });
  });
});
