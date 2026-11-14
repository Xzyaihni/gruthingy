#![allow(clippy::suspicious_else_formatting)]
#![allow(clippy::len_without_is_empty)]
#![allow(clippy::match_like_matches_macro)]

#[allow(unused_imports)]
use std::{process, io::Cursor, path::Path};

#[allow(unused_imports)]
use neural_network::{
    NetworkConfigInfo,
    NeuralNetwork,
    NOptimizer,
    NDictionary,
    OptimizerInfoPtr,
    Optimizer,
    Network
};

#[allow(unused_imports)]
use word_vectorizer::{NetworkDictionary, WordDictionary};

pub use config::Config;

#[allow(unused_imports)]
pub use renderdocapi::*;

mod config;
mod word_vectorizer;

mod renderdocapi;

pub mod neural_network;


pub fn complain<S>(message: S) -> !
where
    S: Into<String>
{
    eprintln!("{}", message.into());

    process::exit(1)
}

#[cfg(not(test))]
pub fn predict(path: impl AsRef<Path>, text: String, amount: usize, temperature: f32) -> String
{
    let path = path.as_ref();

    let network_config = NetworkConfigInfo{
        is_input_one_hot: NDictionary::is_input_one_hot(),
        print_batch_losses: false,
        print_optional_info: false
    };

    type NeuralNetworkType = NeuralNetwork<Network<<NOptimizer as Optimizer>::WeightParam<OptimizerInfoPtr>>, NOptimizer, NDictionary>;

    let mut network: NeuralNetworkType = NeuralNetwork::load(network_config, 1, path).unwrap_or_else(|err|
    {
        complain(format!("could not load network at {} ({err})", path.display()))
    });

    let text = Cursor::new(text.as_bytes());

    let predicted = network.predict_bytes(text, amount, temperature);

    String::from_utf8_lossy(&predicted).into_owned()
}
