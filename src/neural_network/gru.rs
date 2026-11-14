use serde::{Serialize, Deserialize};

use crate::{
    create_weights_container,
    neural_network::{
        OperationsRecorder,
        DiffTensorPtr,
        DiffInputType,
        LayerSizes,
        WeightInfoPtr,
        NetworkUnitNewable,
        network::{NetworkOutput, LayerSize},
        network_unit::{input_dropout, DropoutInfo, NetworkUnit}
    }
};


pub type Gru<T> = WeightsContainer<T>;

create_weights_container!{
    (InputUpdate, LayerSize::Input, LayerSize::Hidden),
    (InputReset, LayerSize::Input, LayerSize::Hidden),
    (InputActivation, LayerSize::Input, LayerSize::Hidden),
    (HiddenUpdate, LayerSize::Hidden, LayerSize::Hidden),
    (HiddenReset, LayerSize::Hidden, LayerSize::Hidden),
    (HiddenActivation, LayerSize::Hidden, LayerSize::Hidden),
    (UpdateBias, LayerSize::One, LayerSize::Hidden),
    (ResetBias, LayerSize::One, LayerSize::Hidden),
    (ActivationBias, LayerSize::One, LayerSize::Hidden)
}

impl NetworkUnitNewable for Gru<WeightInfoPtr>
{
    fn new(recorder: &mut OperationsRecorder, sizes: LayerSizes) -> Self
    {
        WeightsContainer::new_randomized(recorder, sizes)
    }
}

impl NetworkUnit for Gru<WeightInfoPtr>
{
    fn record_feedforward_unit(
        &self,
        recorder: &mut OperationsRecorder,
        previous_state: &[DiffTensorPtr],
        input: DiffInputType,
        dropout: &mut DropoutInfo
    ) -> NetworkOutput<Vec<DiffTensorPtr>, DiffTensorPtr>
    {
        let matmul_inputv_add = |recorder: &mut OperationsRecorder, weights: WeightInfoPtr, input, bias: WeightInfoPtr|
        {
            let dropped_input = input_dropout(recorder, input, dropout.input_probability);

            match dropped_input
            {
                DiffInputType::Normal(x) => recorder.matmulv_add(weights.weight, x, bias.weight),
                DiffInputType::OneHot(x) => recorder.matmul_onehotv_add(weights.weight, x, bias.weight)
            }
        };

        let update_gate_lhs = matmul_inputv_add(recorder, self.get(WeightIndex::InputUpdate), input, self.get(WeightIndex::UpdateBias));
        let reset_gate_lhs = matmul_inputv_add(recorder, self.get(WeightIndex::InputReset), input, self.get(WeightIndex::ResetBias));
        let activation_gate_lhs = matmul_inputv_add(recorder, self.get(WeightIndex::InputActivation), input, self.get(WeightIndex::ActivationBias));

        recorder.name_diff_tensor(update_gate_lhs, "update_gate_lhs");
        recorder.name_diff_tensor(reset_gate_lhs, "reset_gate_lhs");
        recorder.name_diff_tensor(activation_gate_lhs, "activation_gate_lhs");

        let mut do_gate = |gate, hidden: WeightInfoPtr|
        {
            let state_dropped = recorder.dropout(previous_state[0], dropout.hidden_probability);

            let rhs = recorder.matmulv(hidden.weight, state_dropped);

            recorder.add(gate, rhs)
        };

        let update_gate_unactivated = do_gate(update_gate_lhs, self.get(WeightIndex::HiddenUpdate));
        let reset_gate_unactivated = do_gate(reset_gate_lhs, self.get(WeightIndex::HiddenReset));

        let update_gate = recorder.sigmoid(update_gate_unactivated);
        let reset_gate = recorder.sigmoid(reset_gate_unactivated);

        recorder.name_diff_tensor(update_gate, "update_gate");
        recorder.name_diff_tensor(reset_gate, "reset_gate");

        let activation_reset = recorder.mul_componentwise(reset_gate, previous_state[0]);

        let activation_reset_dropped = recorder.dropout(activation_reset,dropout.hidden_probability);

        let activation_gate_rhs = recorder.matmulv(self.get(WeightIndex::HiddenActivation).weight, activation_reset_dropped);

        let activation_gate_unactivated = recorder.add(activation_gate_lhs, activation_gate_rhs);

        let activation_gate = recorder.tanh(activation_gate_unactivated);

        recorder.name_diff_tensor(activation_gate, "activation_gate_activated");

        let hidden_rhs = recorder.mul_componentwise(update_gate, activation_gate);

        let z_m1 = recorder.sub_from_scalar(1.0, update_gate);

        let hidden_lhs = recorder.mul_componentwise(z_m1, previous_state[0]);

        let state = recorder.add(hidden_lhs, hidden_rhs);

        NetworkOutput{
            state: vec![state.clone()],
            output: state
        }
    }

    fn hidden_states() -> usize { 1 }
}
