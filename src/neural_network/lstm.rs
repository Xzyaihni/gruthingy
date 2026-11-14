use crate::{
    create_weights_container,
    neural_network::{
        DiffTensorPtr,
        DiffInputType,
        WeightInfoPtr,
        LayerSizes,
        OperationsRecorder,
        network::{WeightsContainer, NetworkOutput, LayerSize},
        network_unit::{input_dropout, DropoutInfo}
    }
};


create_weights_container!{
    (InputUpdate, LayerSize::Input, LayerSize::Hidden),
    (InputForget, LayerSize::Input, LayerSize::Hidden),
    (InputOutput, LayerSize::Input, LayerSize::Hidden),
    (InputMemory, LayerSize::Input, LayerSize::Hidden),
    (HiddenUpdate, LayerSize::Hidden, LayerSize::Hidden),
    (HiddenForget, LayerSize::Hidden, LayerSize::Hidden),
    (HiddenOutput, LayerSize::Hidden, LayerSize::Hidden),
    (HiddenMemory, LayerSize::Hidden, LayerSize::Hidden),
    (UpdateBias, LayerSize::One, LayerSize::Hidden),
    (ForgetBias, LayerSize::One, LayerSize::Hidden),
    (OutputBias, LayerSize::One, LayerSize::Hidden),
    (MemoryBias, LayerSize::One, LayerSize::Hidden)
}

impl WeightsContainer<WeightInfoPtr>
{
    pub fn new_lstm(recorder: &mut OperationsRecorder, sizes: LayerSizes) -> Self
    {
        WeightsContainer{
            sizes,
            weights: create_weights(recorder, sizes)
        }
    }

    pub fn record_feedforward_unit_lstm(
        &self,
        recorder: &mut OperationsRecorder,
        previous_state: &[DiffTensorPtr],
        input: DiffInputType,
        dropout: &mut DropoutInfo
    ) -> NetworkOutput<Vec<DiffTensorPtr>, DiffTensorPtr>
    {
        let matmul_inputv_add = |recorder: &mut OperationsRecorder, weights: WeightInfoPtr, bias: WeightInfoPtr|
        {
            let dropped_input = input_dropout(recorder, input, dropout.input_probability);

            match dropped_input
            {
                DiffInputType::Normal(x) => recorder.matmulv_add(weights, x, bias),
                DiffInputType::OneHot(x) => recorder.matmul_onehotv_add(weights, x, bias)
            }
        };

        let update_gate_lhs = matmul_inputv_add(recorder, self.get(WeightIndex::InputUpdate as usize), self.get(WeightIndex::UpdateBias as usize));
        let forget_gate_lhs = matmul_inputv_add(recorder, self.get(WeightIndex::InputForget as usize), self.get(WeightIndex::ForgetBias as usize));
        let output_gate_lhs = matmul_inputv_add(recorder, self.get(WeightIndex::InputOutput as usize), self.get(WeightIndex::OutputBias as usize));
        let memory_gate_lhs = matmul_inputv_add(recorder, self.get(WeightIndex::InputMemory as usize), self.get(WeightIndex::MemoryBias as usize));

        recorder.name_diff_tensor(update_gate_lhs, "update_gate_lhs");
        recorder.name_diff_tensor(forget_gate_lhs, "forget_gate_lhs");
        recorder.name_diff_tensor(output_gate_lhs, "output_gate_lhs");
        recorder.name_diff_tensor(memory_gate_lhs, "memory_gate_lhs");

        let mut do_gate = |gate, hidden: WeightInfoPtr, previous_hidden|
        {
            let state_dropped = recorder.dropout(previous_hidden, dropout.hidden_probability);

            let rhs = recorder.matmulv(hidden, state_dropped);

            recorder.add(gate, rhs)
        };

        let update_gate_unactivated = do_gate(update_gate_lhs, self.get(WeightIndex::HiddenUpdate as usize), previous_state[0]);
        let forget_gate_unactivated = do_gate(forget_gate_lhs, self.get(WeightIndex::HiddenForget as usize), previous_state[0]);
        let output_gate_unactivated = do_gate(output_gate_lhs, self.get(WeightIndex::HiddenOutput as usize), previous_state[0]);
        let memory_gate_unactivated = do_gate(memory_gate_lhs, self.get(WeightIndex::HiddenMemory as usize), previous_state[0]);

        let update_gate = recorder.sigmoid(update_gate_unactivated);
        let forget_gate = recorder.sigmoid(forget_gate_unactivated);
        let output_gate = recorder.sigmoid(output_gate_unactivated);
        let memory_gate = recorder.tanh(memory_gate_unactivated);

        recorder.name_diff_tensor(update_gate, "update_gate");
        recorder.name_diff_tensor(forget_gate, "forget_gate");
        recorder.name_diff_tensor(output_gate, "output_gate");
        recorder.name_diff_tensor(memory_gate, "memory_gate");

        let memory_rhs = recorder.mul_componentwise(update_gate, memory_gate);
        recorder.name_diff_tensor(memory_rhs, "memory_rhs");

        let memory_lhs = recorder.mul_componentwise(forget_gate, previous_state[1]);
        recorder.name_diff_tensor(memory_lhs, "memory_lhs");

        let memory = recorder.add(memory_lhs, memory_rhs);
        recorder.name_diff_tensor(memory, "memory");

        let hidden = {
            let hidden_rhs = recorder.tanh(memory);
            recorder.name_diff_tensor(hidden_rhs, "hidden_rhs");

            recorder.mul_componentwise(output_gate, hidden_rhs)
        };

        recorder.name_diff_tensor(hidden, "hidden");

        let hidden_copy = recorder.copy(hidden);
        recorder.name_diff_tensor(hidden, "hidden_copy");

        let state = vec![hidden_copy, memory];

        NetworkOutput{
            state,
            output: hidden_copy
        }
    }
}

#[cfg(test)]
mod tests
{
    use std::iter;

    use super::*;

    use crate::neural_network::{close_enough, RnnCell, ShapedTensorIndex, LayerType, LayerSizes, WeightsFullInfo};


    fn assert_close_enough(a: f32, b: f32, epsilon: f32)
    {
        assert!(close_enough(a, b, epsilon), "a: {a}, b: {b}");
    }

    #[test]
    fn lstm_works()
    {
        let mut recorder = OperationsRecorder::new();

        let one_weight = |recorder: &mut OperationsRecorder, value: f32|
        {
            let w = recorder.set_new_tensor_gradientable(LayerType::from_boxed([value].into(), 1, 1).into());

            recorder.allow_discard(w.as_value());

            w
        };

        let mut one_weight_info = |name: &'static str, value: f32|
        {
            let weight = one_weight(&mut recorder, value);
            recorder.name_diff_tensor(weight, name);

            WeightsFullInfo{
                weights: weight,
                previous_size: 1,
                this_size: 1,
                name: name.to_owned()
            }
        };

        /*
        InputUpdate
        InputForget
        InputOutput
        InputMemory
        HiddenUpdate
        HiddenForget
        HiddenOutput
        HiddenMemory
        UpdateBias
        ForgetBias
        OutputBias
        MemoryBias
        Output
        */

        let mut weights = iter::repeat_n(WeightsFullInfo{
            weights: DiffTensorPtr::undefined(),
            previous_size: 0,
            this_size: 0,
            name: String::new()
        }, 12).collect::<Vec<_>>();

        let mut set_one = |index: WeightIndex, name: &'static str, value: f32|
        {
            weights[index as usize] = one_weight_info(name, value);
        };

        macro_rules! set_weights
        {
            ($($name:ident, $value:literal);+) =>
            {
                $(
                set_one(WeightIndex::$name, stringify!($name), $value);
                )+
            }
        }

        set_weights!{
            InputUpdate, 1.65;
            InputForget, 1.63;
            InputOutput, -0.19;
            InputMemory, 0.94;
            HiddenUpdate, 2.00;
            HiddenForget, 2.70;
            HiddenOutput, 4.38;
            HiddenMemory, 1.41;
            UpdateBias, 0.62;
            ForgetBias, 1.62;
            OutputBias, 0.59;
            MemoryBias, -0.32
        };

        let lstm: WeightsContainer<WeightInfoPtr> = WeightsContainer{
            sizes: LayerSizes{hidden: 1, initial_input: 1, input: 1, output: 1, final_output: 1, layers: 1, batch_size: 1},
            weights
        };

        let state = vec![
            one_weight(&mut recorder, 1.0),
            one_weight(&mut recorder, 2.0)
        ];

        let input = one_weight(&mut recorder, 1.0);

        recorder.name_diff_tensor(input, "input");

        let output = {
            let mut dropout_info = DropoutInfo{
                input_probability: 0.0,
                hidden_probability: 0.0
            };

            let output = lstm.record_feedforward_unit(&mut recorder, &state, DiffInputType::Normal(input), &mut dropout_info, RnnCell::Lstm);

            NetworkOutput{
                state: output.state,
                output: output.output
            }
        };

        let epsilon = 0.001;

        recorder.finish();

        let memory = output.state[1].as_value();
        let hidden = output.state[0].as_value();

        recorder.store_tensor_as_output(memory);
        recorder.store_tensor_as_output(hidden);

        recorder.gradient(output.output.into());

        recorder.resolve_memory(true);

        let memory = recorder.resolve_tensor_ptr(memory);
        let hidden = recorder.resolve_tensor_ptr(hidden);

        recorder.calculate(0, true);

        let single_value = |l: ShapedTensorIndex|
        {
            recorder.get_tensor_blocking(l).as_vec()[0]
        };

        assert_close_enough(single_value(memory), 2.947, epsilon);
        assert_close_enough(single_value(hidden), 0.986229, epsilon);
    }
}
