use std::{
    env,
    iter,
    process,
    fs::File,
    path::{Path, PathBuf},
    fmt::{self, Display},
    collections::HashSet,
    num::{ParseIntError, ParseFloatError}
};

use crate::complain;

use serde::{Serialize, Deserialize};


enum ArgError
{
    Parse(String),
    EnumParse{value: String, all: String},
    UnexpectedArg(String),
    DuplicateArg(String),
    MissingValue(String)
}

impl Display for ArgError
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
    {
        write!(f, "{}", match self
        {
            Self::Parse(x) => format!("error parsing {x}"),
            Self::EnumParse{value: x, all} => format!("error parsing {x}, available options: {all}"),
            Self::UnexpectedArg(x) => format!("unexpected argument {x}"),
            Self::DuplicateArg(x) => format!("duplicate argument {x}"),
            Self::MissingValue(x) => format!("missing value after {x} argument")
        })
    }
}

impl From<(&str, ParseIntError)> for ArgError
{
    fn from(value: (&str, ParseIntError)) -> Self
    {
        Self::Parse(value.0.to_owned())
    }
}

impl From<(&str, ParseFloatError)> for ArgError
{
    fn from(value: (&str, ParseFloatError)) -> Self
    {
        Self::Parse(value.0.to_owned())
    }
}

enum ArgType
{
    Variable,
    Flag(bool),
    Help
}

#[derive(Debug)]
enum ArgParseInfo
{
    Variable(String),
    Flag(bool)
}

impl ArgParseInfo
{
    pub fn flag(self) -> bool
    {
        match self
        {
            Self::Flag(x) => x,
            x => panic!("incorrect value: {x:?}")
        }
    }

    pub fn variable(self) -> String
    {
        match self
        {
            Self::Variable(x) => x,
            x => panic!("incorrect value: {x:?}")
        }
    }
}

struct ArgInfo<'a>
{
    value: Option<&'a mut dyn ArgParsable>,
    short: Option<char>,
    long: String,
    description: String,
    kind: ArgType,
    encountered: bool
}

impl<'a> ArgInfo<'a>
{
    pub fn help(&self, longest_arg: usize) -> String
    {
        let head = self.help_head();

        // this technically would overpad if the longest arg isnt a variable but wutever
        // i dont rly care
        let padded = longest_arg + "-a, --=VALUE".len();

        format!(" {head:<padded$}  {}", self.description)
    }

    fn help_head(&self) -> String
    {
        let mut line = match self.short
        {
            Some(c) => format!("-{c},"),
            None => "   ".to_owned()
        };

        line += &format!(" --{}", self.long);

        if let ArgType::Variable = self.kind
        {
            line += "=VALUE";
        }

        line
    }
}

struct ArgParser<'a>
{
    args: Vec<ArgInfo<'a>>
}

impl<'a> ArgParser<'a>
{
    pub fn new() -> Self
    {
        Self{args: Vec::new()}
    }

    pub fn push(
        &mut self,
        value: &'a mut dyn ArgParsable,
        short: impl Into<Option<char>>,
        long: impl Into<String>,
        description: impl Into<String>
    )
    {
        self.args.push(ArgInfo{
            description: description.into() + &Self::maybe_default(value),
            value: Some(value),
            short: short.into(),
            long: long.into(),
            kind: ArgType::Variable,
            encountered: false
        });
    }

    pub fn push_flag(
        &mut self,
        value: &'a mut dyn ArgParsable,
        short: impl Into<Option<char>>,
        long: impl Into<String>,
        description: impl Into<String>,
        state: bool
    )
    {
        self.args.push(ArgInfo{
            description: description.into(),
            value: Some(value),
            short: short.into(),
            long: long.into(),
            kind: ArgType::Flag(state),
            encountered: false
        });
    }

    fn maybe_default(value: &mut dyn ArgParsable) -> String
    {
        match value.display_default()
        {
            Some(x) => format!(" (default {x})"),
            None => String::new()
        }
    }

    pub fn parse(mut self, mut args: impl Iterator<Item=String>) -> Result<(), ArgError>
    {
        self.args.push(ArgInfo{
            value: None,
            short: Some('h'),
            long: "help".to_owned(),
            description: "shows this message".to_owned(),
            kind: ArgType::Help,
            encountered: false
        });

        self.validate();

        while let Some(raw_arg) = args.next()
        {
            if let Some(arg) = raw_arg.strip_prefix("--")
            {
                if let Some(found) = self.args.iter_mut().find(|this_arg| this_arg.long == arg)
                {
                    if let ArgType::Help = found.kind
                    {
                        self.print_help();
                    }

                    Self::on_arg(&mut args, found, &raw_arg)?;
                } else
                {
                    return Err(ArgError::UnexpectedArg(raw_arg));
                }
            } else if let Some(arg) = raw_arg.strip_prefix('-')
            {
                if arg.len() != 1
                {
                    return Err(ArgError::UnexpectedArg(raw_arg));
                }

                let c = arg.chars().next().unwrap();

                if let Some(found) = self.args.iter_mut().find(|arg| arg.short == Some(c))
                {
                    if let ArgType::Help = found.kind
                    {
                        self.print_help();
                    }

                    Self::on_arg(&mut args, found, &raw_arg)?;
                } else
                {
                    return Err(ArgError::UnexpectedArg(raw_arg));
                }
            } else
            {
                return Err(ArgError::UnexpectedArg(raw_arg));
            }
        }

        Ok(())
    }

    fn print_help(self) -> !
    {
        println!("usage: {} [args]", env::args().next().unwrap());

        let longest_arg = self.args.iter().map(|arg| arg.long.len()).max()
            .unwrap_or(0);

        for arg in self.args
        {
            println!("{}", arg.help(longest_arg));
        }

        process::exit(0)
    }

    fn on_arg(
        mut args: impl Iterator<Item=String>,
        arg: &mut ArgInfo,
        arg_value: &str
    ) -> Result<(), ArgError>
    {
        if arg.encountered
        {
            return Err(ArgError::DuplicateArg(arg_value.to_owned()));
        }

        arg.encountered = true;

        let info = match arg.kind
        {
            ArgType::Variable =>
            {
                let value = args.next().ok_or_else(||
                {
                    ArgError::MissingValue(arg_value.to_owned())
                })?;

                ArgParseInfo::Variable(value)
            },
            ArgType::Flag(x) => ArgParseInfo::Flag(x),
            ArgType::Help => unreachable!()
        };

        arg.value.as_mut().unwrap().parse(info)?;

        Ok(())
    }

    fn validate(&self)
    {
        let short_args = self.args.iter()
            .filter_map(|arg| arg.short.as_ref());

        let c_set: HashSet<&char> = short_args.clone().collect();
        assert_eq!(c_set.len(), short_args.count());
    }
}

trait DisplayableDefault
{
    fn display_default(&self) -> Option<String>;
}

macro_rules! impl_displayable_default
{
    ($this_t:ident) =>
    {
        impl DisplayableDefault for $this_t
        {
            fn display_default(&self) -> Option<String>
            {
                Some(self.to_string())
            }
        }
    }
}

impl DisplayableDefault for PathBuf
{
    fn display_default(&self) -> Option<String>
    {
        Some(self.display().to_string())
    }
}

impl_displayable_default!{String}
impl_displayable_default!{bool}
impl_displayable_default!{f32}
impl_displayable_default!{f64}
impl_displayable_default!{usize}
impl_displayable_default!{u8}
impl_displayable_default!{u16}
impl_displayable_default!{u32}
impl_displayable_default!{u64}
impl_displayable_default!{u128}
impl_displayable_default!{isize}
impl_displayable_default!{i8}
impl_displayable_default!{i16}
impl_displayable_default!{i32}
impl_displayable_default!{i64}
impl_displayable_default!{i128}

impl<T: DisplayableDefault> DisplayableDefault for Option<T>
{
    fn display_default(&self) -> Option<String>
    {
        self.as_ref().and_then(|v| v.display_default())
    }
}

trait ParsableInner
where
    Self: Sized
{
    fn parse_inner(value: &str) -> Result<Self, ArgError>;
}

trait ParsableEnum
{
    type Iter: Iterator<Item=Self>;


    fn iter() -> Self::Iter;
    fn as_string(&self) -> String;
    fn list_all() -> String;
}

macro_rules! iterable_enum
{
    (enum $enum_name:ident
    {
        $($key:ident),+
    }) =>
    {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum $enum_name
        {
            $($key,)+
        }

        impl $enum_name
        {
            const fn len() -> usize
            {
                [
                    $(stringify!($key),)+
                ].len()
            }
        }

        impl fmt::Display for $enum_name
        {
            fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result
            {
                write!(f, "{}", self.as_string())
            }
        }

        impl DisplayableDefault for $enum_name
        {
            fn display_default(&self) -> Option<String>
            {
                Some(self.as_string())
            }
        }

        impl ParsableEnum for $enum_name
        {
            type Iter = std::array::IntoIter<Self, { Self::len() }>;


            fn iter() -> Self::Iter
            {
                [
                    $(Self::$key,)+
                ].into_iter()
            }

            fn as_string(&self) -> String
            {
                match self
                {
                    $(Self::$key =>
                    {
                        let raw = stringify!($key);

                        let tail = raw.chars().skip(1).flat_map(|c|
                        {
                            if c.is_lowercase()
                            {
                                vec![c]
                            } else
                            {
                                iter::once('_').chain(c.to_lowercase()).collect::<Vec<_>>()
                            }
                        });

                        raw.chars().take(1).flat_map(char::to_lowercase).chain(tail)
                            .collect::<String>()
                    },)+
                }
            }

            fn list_all() -> String
            {
                Self::iter().map(|x| x.as_string()).reduce(|acc, x|
                {
                    acc + ", " + &x
                }).unwrap_or_default()
            }
        }
    }
}

iterable_enum!
{
    enum ProgramMode
    {
        TrainUntilBest,
        Train,
        Run,
        Test,
        CreateDictionary,
        CreateBpe,
        TrainEmbeddings,
        ClosestEmbeddings,
        WeightsImage,
        AccuracyData
    }
}

iterable_enum!
{
    enum ActivationFunction
    {
        Relu,
        LeakyRelu,
        GaussianRelu
    }
}

impl Default for ActivationFunction
{
    fn default() -> Self
    {
        Self::Relu
    }
}

iterable_enum!
{
    enum Cell
    {
        Gru,
        Lstm,
        Star
    }
}

impl Default for Cell
{
    fn default() -> Self
    {
        Self::Star
    }
}

impl<T: ParsableEnum> ParsableInner for T
{
    fn parse_inner(value: &str) -> Result<Self, ArgError>
    {
        let value = value.to_lowercase();

        Self::iter().find(|x| x.as_string() == value)
            .ok_or_else(||
            {
                ArgError::EnumParse{value: value.to_owned(), all: Self::list_all()}
            })
    }
}

impl ParsableInner for PathBuf
{
    fn parse_inner(value: &str) -> Result<Self, ArgError>
    {
        Ok(value.into())
    }
}

impl ParsableInner for String
{
    fn parse_inner(value: &str) -> Result<Self, ArgError>
    {
        Ok(value.to_owned())
    }
}

impl ParsableInner for usize
{
    fn parse_inner(value: &str) -> Result<Self, ArgError>
    {
        value.parse::<usize>().map_err(|err| (value, err).into())
    }
}

impl ParsableInner for f32
{
    fn parse_inner(value: &str) -> Result<Self, ArgError>
    {
        value.parse::<f32>().map_err(|err| (value, err).into())
    }
}

trait ArgParsable: DisplayableDefault
{
    fn parse(&mut self, value: ArgParseInfo) -> Result<(), ArgError>;
}

impl ArgParsable for bool
{
    fn parse(&mut self, value: ArgParseInfo) -> Result<(), ArgError>
    {
        *self = value.flag();

        Ok(())
    }
}

impl<T: ParsableInner + DisplayableDefault> ArgParsable for T
{
    fn parse(&mut self, value: ArgParseInfo) -> Result<(), ArgError>
    {
        *self = T::parse_inner(&value.variable())?;

        Ok(())
    }
}

impl<T: ParsableInner + DisplayableDefault> ArgParsable for Option<T>
{
    fn parse(&mut self, value: ArgParseInfo) -> Result<(), ArgError>
    {
        *self = Some(T::parse_inner(&value.variable())?);

        Ok(())
    }
}

fn parent_dir_of(path: &PathBuf) -> PathBuf
{
    path.parent().map(|x| x.to_path_buf()).unwrap_or_else(|| PathBuf::new())
}

#[derive(Clone)]
pub struct Config
{
    pub iterations: usize,
    pub batch_size: usize,
    pub hidden_size: usize,
    pub layers_amount: usize,
    pub steps_num: usize,
    pub steps_deviation: f32,
    pub embeddings_size: usize,
    pub output_embeddings_size: usize,
    pub learning_rate: Option<f32>,
    pub lambda: Option<f32>,
    pub calculate_accuracy: bool,
    pub calculate_perplexity: bool,
    pub network_path: PathBuf,
    pub embeddings_path: PathBuf,
    pub test_path: Option<String>,
    pub training_losses_path: Option<PathBuf>,
    pub input: Option<String>,
    pub output: Option<String>,
    pub keep_state: bool,
    pub tokens_amount: usize,
    pub temperature: f32,
    pub inputs_in_flight: Option<usize>,
    pub block_for_test: bool,
    pub patience: usize,
    pub lr_factor: f32,
    pub bpe_limit: Option<usize>,
    pub input_dropout_probability: f32,
    pub dropout_probability: f32,
    pub bpe_dropout_probability: f32,
    pub gradient_clip: Option<f32>,
    pub replace_invalid: bool,
    pub less_info: bool,
    pub optional_info: bool,
    pub correct_guesses: bool,
    pub top_guesses: bool,
    pub infinite_loop: bool,
    pub activation_function: ActivationFunction,
    pub cell: Cell,
    pub mode: ProgramMode,
    pub dictionary_path: PathBuf
}

impl Config
{
    pub fn parse(args: impl Iterator<Item=String>) -> Self
    {
        let mut iterations = 100;
        let mut batch_size = 32;
        let mut hidden_size = 256;
        let mut layers_amount = 8;
        let mut steps_num = 100;
        let mut steps_deviation = 0.1;
        let mut embeddings_size = 32;
        let mut output_embeddings_size = 64;
        let mut learning_rate = None;
        let mut lambda = None;
        let mut calculate_accuracy = false;
        let mut calculate_perplexity = false;
        let mut network_path: PathBuf = "network.nn".into();
        let mut embeddings_path = "embeddings.nn".into();
        let mut test_path = None;
        let mut training_losses_path: Option<PathBuf> = None;
        let mut input = None;
        let mut output = None;
        let mut keep_state = true;
        let mut tokens_amount = 100;
        let mut temperature = 1.0;
        let mut inputs_in_flight = 100;
        let mut block_for_test = false;
        let mut patience = 20;
        let mut lr_factor = 0.1;
        let mut bpe_limit = None;
        let mut input_dropout_probability = 0.0;
        let mut dropout_probability = 0.0;
        let mut bpe_dropout_probability = 0.0;
        let mut gradient_clip = 0.0;
        let mut replace_invalid = true;
        let mut dictionary_path: PathBuf = "dictionary.txt".into();
        let mut less_info = false;
        let mut optional_info = false;
        let mut correct_guesses = false;
        let mut top_guesses = false;
        let mut infinite_loop = false;
        let mut activation_function = ActivationFunction::default();
        let mut cell = Cell::default();
        let mut mode = None;

        let mut parser = ArgParser::new();

        parser.push(&mut iterations, 'I', "iterations", "the amount of iterations to train for");
        parser.push(&mut batch_size, 'b', "batch", "minibatch size");
        parser.push(&mut hidden_size, None, "hidden", "hidden layers size");
        parser.push(&mut layers_amount, None, "layers", "amount of hidden layers");
        parser.push(&mut steps_num, 's', "steps", "amount of timesteps the network remembers");
        parser.push(&mut steps_deviation, 'D', "deviation", "deviation of the steps number as a fraction");
        parser.push(&mut embeddings_size, 'e', "embeddings", "size of the embeddings vector");
        parser.push(&mut output_embeddings_size, None, "output-embeddings", "size of the output embeddings vector");
        parser.push(&mut learning_rate, 'l', "learning-rate", "learning rate for the optimizer");
        parser.push(&mut lambda, None, "lambda", "lambda for the adamw optimizer");
        parser.push_flag(&mut calculate_accuracy, 'a', "accuracy", "calculate accuracy", true);
        parser.push_flag(&mut calculate_perplexity, None, "perplexity", "calculate perplexity", true);
        parser.push(&mut network_path, 'p', "path", "path to the network");
        parser.push(&mut embeddings_path, 'E', "embeddings-path", "path to the embeddings network");
        parser.push(&mut input, 'i', "input", "input");
        parser.push(&mut output, 'o', "output", "output path");
        parser.push_flag(&mut keep_state, None, "reset-state", "reset hidden state after each minibatch", false);
        parser.push(&mut test_path, None, "test-path", "path to validation file");
        parser.push(&mut training_losses_path, None, "training-losses-path", "path to output training losses to");
        parser.push(&mut tokens_amount, 'n', "number", "number of tokens to generate");
        parser.push(&mut temperature, 'T', "temperature", "softmax temperature");
        parser.push(&mut inputs_in_flight, None, "in-flight", "inputs in flight for inference, more is faster but uses more memory, 0 for unlimited");
        parser.push_flag(&mut block_for_test, None, "blocking-test", "wait for the test to finish in train_until_best", true);
        parser.push(&mut patience, None, "patience", "n -I runs of non-decreasing validation loss in train_until_best until lr reduction");
        parser.push(&mut lr_factor, None, "lr-factor", "factor by which to multiply learning rate in train_until_best");
        parser.push(&mut bpe_limit, None, "bpe-limit", "maximum amount of ngrams in a bpe, dynamic by default");
        parser.push(&mut input_dropout_probability, None, "input-dropout", "input dropout probability");
        parser.push(&mut dropout_probability, None, "dropout", "dropout probability");
        parser.push(&mut bpe_dropout_probability, None, "bpe-dropout", "bpe dropout probability");
        parser.push(&mut gradient_clip, None, "gradient-clip", "magnitude at which gradient vectors get clipped");
        parser.push_flag(&mut replace_invalid, 'r', "raw", "dont replace invalid utf8", false);
        parser.push_flag(&mut less_info, None, "less-info", "display less info when training", true);
        parser.push_flag(&mut optional_info, None, "optional-info", "display additional info", true);
        parser.push_flag(&mut correct_guesses, None, "correct-guesses", "show bool instead of certainty in accuracy_data mode", true);
        parser.push_flag(&mut top_guesses, None, "top-guesses", "show guess place from the top instead of certainty in accuracy_data mode", true);
        parser.push_flag(&mut infinite_loop, None, "loop", "training never stops, instead saves the network every -I iterations", true);
        parser.push(&mut activation_function, None, "activation-function", "activation function for the output layer");
        parser.push(&mut cell, 'c', "cell", "recurrent cell of the network");
        parser.push(&mut mode, 'm', "mode", "program mode");
        parser.push(&mut dictionary_path, 'd', "dictionary", "path to the dictionary");

        parser.parse(args).unwrap_or_else(|err|
        {
            complain(err.to_string())
        });

        let mode = mode.unwrap_or_else(||
        {
            let modes = ProgramMode::list_all();

            complain(format!("provide a valid mode: {modes}"))
        });

        let gradient_clip = (gradient_clip != 0.0).then_some(gradient_clip);

        let inputs_in_flight = (inputs_in_flight != 0).then_some(inputs_in_flight);

        let training_losses_path = training_losses_path.map(|path| parent_dir_of(&network_path).join(path));
        let dictionary_path = parent_dir_of(&network_path).join(dictionary_path);

        Self{
            iterations,
            batch_size,
            hidden_size,
            layers_amount,
            steps_num,
            steps_deviation,
            embeddings_size,
            output_embeddings_size,
            learning_rate,
            lambda,
            calculate_accuracy,
            calculate_perplexity,
            network_path,
            embeddings_path,
            test_path,
            training_losses_path,
            input,
            output,
            keep_state,
            tokens_amount,
            temperature,
            inputs_in_flight,
            block_for_test,
            patience,
            lr_factor,
            bpe_limit,
            input_dropout_probability,
            dropout_probability,
            bpe_dropout_probability,
            gradient_clip,
            replace_invalid,
            dictionary_path,
            less_info,
            optional_info,
            correct_guesses,
            top_guesses,
            infinite_loop,
            activation_function,
            cell,
            mode
        }
    }

    pub fn any_dropout(&self) -> bool
    {
        self.input_dropout_probability != 0.0 || self.dropout_probability != 0.0 || self.bpe_dropout_probability != 0.0
    }

    pub fn get_input(&self) -> &str
    {
        self.input.as_ref().unwrap_or_else(||
        {
            complain("plz provide the input (-i or --input)")
        })
    }

    fn network_dir(&self) -> PathBuf
    {
        parent_dir_of(&self.network_path)
    }

    pub fn try_get_output(&self) -> Option<PathBuf>
    {
        self.output.as_ref().map(|output_path| self.network_dir().join(output_path))
    }

    #[allow(dead_code)]
    pub fn get_output(&self) -> PathBuf
    {
        self.try_get_output().unwrap_or_else(||
        {
            complain("plz provide the output (-o or --output)")
        })
    }

    #[allow(dead_code)]
    pub fn get_output_with_default(&self, default_path: &str) -> PathBuf
    {
        self.try_get_output().unwrap_or_else(|| self.network_dir().join(default_path))
    }

    pub fn get_input_file(&self) -> File
    {
        Self::get_file_inner(self.get_input())
    }

    pub fn get_test_file(&self) -> Option<File>
    {
        self.test_path.as_ref().map(|x| Self::get_file_inner(x))
    }

    fn get_file_inner(path: impl AsRef<Path>) -> File
    {
        let path = path.as_ref();

        File::open(path)
            .unwrap_or_else(|err|
            {
                complain(format!("give a valid file plz, cant open {} ({err})", path.display()))
            })
    }
}
